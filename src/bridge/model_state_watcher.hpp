// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <Python.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace gaudirt::generic {

// Watches a set of Python dicts and types via CPython 3.12 PEP 699 watchers
// so Dynamo's tag_safe_root pruning remains 100% sound across non-nn.Module
// helper objects attached to a compiled model. All methods execute with the
// Python GIL held.
class ModelStateWatcher {
 public:
  ModelStateWatcher() = default;
  ModelStateWatcher(const ModelStateWatcher&) = delete;
  ModelStateWatcher& operator=(const ModelStateWatcher&) = delete;

  ~ModelStateWatcher() {
    clear();
  }

  static bool supported() noexcept {
#if PY_VERSION_HEX >= 0x030C0000
    return ensure_watchers_registered();
#else
    return false;
#endif
  }

  bool watch_dict(pybind11::handle obj) {
#if PY_VERSION_HEX >= 0x030C0000
    if (!PyDict_CheckExact(obj.ptr()) && !PyDict_Check(obj.ptr())) return false;
    if (!ensure_watchers_registered()) return false;
    PyObject* dict = obj.ptr();
    if (!dicts_.insert(dict).second) return true;
    auto& list = dict_registry()[dict];
    const bool first = list.empty();
    list.push_back(this);
    if (first && PyDict_Watch(dict_watcher_id_, dict) != 0) {
      PyErr_Clear();
      list.pop_back();
      dict_registry().erase(dict);
      dicts_.erase(dict);
      return false;
    }
    return true;
#else
    (void)obj;
    return false;
#endif
  }

  bool watch_type(pybind11::handle obj) {
#if PY_VERSION_HEX >= 0x030C0000
    if (!PyType_Check(obj.ptr())) return false;
    if (!ensure_watchers_registered()) return false;
    PyObject* tp = obj.ptr();
    if (type_weakrefs_.find(tp) != type_weakrefs_.end()) return true;
    PyObject* wr = PyWeakref_NewRef(tp, nullptr);
    if (!wr) {
      PyErr_Clear();
      return false;
    }
    auto& list = type_registry()[tp];
    const bool first = list.empty();
    list.push_back(this);
    if (first && PyType_Watch(type_watcher_id_, tp) != 0) {
      PyErr_Clear();
      list.pop_back();
      type_registry().erase(tp);
      Py_DECREF(wr);
      return false;
    }
    type_weakrefs_.emplace(tp, wr);
    return true;
#else
    (void)obj;
    return false;
#endif
  }

  bool valid() const noexcept { return !invalidated_; }

  bool check_guard(pybind11::handle) const noexcept { return !invalidated_; }

  void invalidate() noexcept { invalidated_ = true; }

  void clear() {
#if PY_VERSION_HEX >= 0x030C0000
    if (!Py_IsInitialized()) {
      dicts_.clear();
      type_weakrefs_.clear();
      return;
    }
    auto& dreg = dict_registry();
    for (PyObject* dict : dicts_) {
      auto it = dreg.find(dict);
      if (it == dreg.end()) continue;
      auto& vec = it->second;
      vec.erase(std::remove(vec.begin(), vec.end(), this), vec.end());
      if (vec.empty()) {
        if (dict_watcher_id_ >= 0) {
          PyDict_Unwatch(dict_watcher_id_, dict);
          PyErr_Clear();
        }
        dreg.erase(it);
      }
    }
    dicts_.clear();

    auto& treg = type_registry();
    for (auto& [tp, wr] : type_weakrefs_) {
      auto it = treg.find(tp);
      if (it != treg.end()) {
        auto& vec = it->second;
        vec.erase(std::remove(vec.begin(), vec.end(), this), vec.end());
        if (vec.empty()) {
          if (type_watcher_id_ >= 0) {
            PyObject* target = PyWeakref_GetObject(wr);
            if (target && target != Py_None) {
              Py_INCREF(target);
              PyType_Unwatch(type_watcher_id_, target);
              PyErr_Clear();
              Py_DECREF(target);
            }
          }
          treg.erase(it);
        }
      }
      Py_DECREF(wr);
    }
    type_weakrefs_.clear();
#endif
  }

 private:
#if PY_VERSION_HEX >= 0x030C0000
  static std::unordered_map<PyObject*, std::vector<ModelStateWatcher*>>& dict_registry() {
    static auto* reg = new std::unordered_map<PyObject*, std::vector<ModelStateWatcher*>>();
    return *reg;
  }

  static std::unordered_map<PyObject*, std::vector<ModelStateWatcher*>>& type_registry() {
    static auto* reg = new std::unordered_map<PyObject*, std::vector<ModelStateWatcher*>>();
    return *reg;
  }

  static int on_dict_event(PyDict_WatchEvent event, PyObject* dict, PyObject*, PyObject*) {
    if (event == PyDict_EVENT_CLONED) return 0;
    auto& reg = dict_registry();
    auto it = reg.find(dict);
    if (it == reg.end()) return 0;
    for (auto* w : it->second) {
      w->invalidated_ = true;
      if (event == PyDict_EVENT_DEALLOCATED) {
        w->dicts_.erase(dict);
      }
    }
    if (event == PyDict_EVENT_DEALLOCATED) {
      reg.erase(it);
    }
    return 0;
  }

  static int on_type_event(PyTypeObject* type) {
    auto& reg = type_registry();
    auto it = reg.find(reinterpret_cast<PyObject*>(type));
    if (it == reg.end()) return 0;
    for (auto* w : it->second) {
      w->invalidated_ = true;
    }
    return 0;
  }

  static bool ensure_watchers_registered() {
    if (registered_) return dict_watcher_id_ >= 0 && type_watcher_id_ >= 0;
    registered_ = true;
    dict_watcher_id_ = PyDict_AddWatcher(&on_dict_event);
    if (dict_watcher_id_ < 0) PyErr_Clear();
    type_watcher_id_ = PyType_AddWatcher(&on_type_event);
    if (type_watcher_id_ < 0) PyErr_Clear();
    return dict_watcher_id_ >= 0 && type_watcher_id_ >= 0;
  }

  static inline bool registered_ = false;
  static inline int dict_watcher_id_ = -1;
  static inline int type_watcher_id_ = -1;
  std::unordered_set<PyObject*> dicts_;
  std::unordered_map<PyObject*, PyObject*> type_weakrefs_;
#endif
  bool invalidated_ = false;
};

}  // namespace gaudirt::generic
