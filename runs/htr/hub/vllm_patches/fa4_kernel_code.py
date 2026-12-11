"""Newer FlashAttention 4 kernel code for an older vLLM (CURATION E99, 11 Dec 2026).

The FlashAttention 4 code bundled in our vLLM (fa3b9d137, 29 Oct) faults with an illegal memory access when several
pages of different lengths are packed into one encoder call: 4 of 5 runs on the 200 test pages at 64 in flight. Found
by swapping: vLLM main (81444e56e) with only the old `vllm_flash_attn/cute` and `flash_attn_interface.py` put in
faults 3 of 3; our vLLM with only main's put in is clean 3 of 3; libraries (CUDA compiler packages, FlashInfer) make
no difference.

FA4_CODE=<folder holding main's `cute/` and `flash_attn_interface.py`> makes those two load from that folder; the
installed package is not touched and the compiled FlashAttention 2 and 3 libraries still come from it.
"""

import importlib.abc
import importlib.util
import os
import sys

PACKAGE = "vllm.vllm_flash_attn"


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self, folder: str) -> None:
        self.folder = folder

    def find_spec(self, name, path=None, target=None):
        if name == f"{PACKAGE}.flash_attn_interface":
            return importlib.util.spec_from_file_location(name, os.path.join(self.folder, "flash_attn_interface.py"))
        if name == f"{PACKAGE}.cute":
            cute = os.path.join(self.folder, "cute")
            return importlib.util.spec_from_file_location(
                name, os.path.join(cute, "__init__.py"), submodule_search_locations=[cute]
            )
        return None


def register() -> None:
    folder = os.environ.get("FA4_CODE")
    if not folder or any(isinstance(finder, _Finder) for finder in sys.meta_path):
        return
    if f"{PACKAGE}.cute" in sys.modules:
        raise RuntimeError("FA4_CODE: vLLM's FlashAttention 4 code was imported before the plug-in ran")
    if not os.path.isfile(os.path.join(folder, "cute", "__init__.py")):
        raise RuntimeError(f"FA4_CODE: no cute/__init__.py under {folder}")
    sys.meta_path.insert(0, _Finder(folder))
    name = f"{PACKAGE}.flash_attn_interface"
    old = sys.modules.get(name)
    if old is None:
        return  # not imported yet: the finder serves it
    # vLLM imports the interface before its plug-ins: load the newer one in its place and hand its functions to the
    # places that hold the old ones by name (the package and fa_utils; callers look them up there at each call)
    spec = _Finder(folder).find_spec(name)
    new = importlib.util.module_from_spec(spec)
    sys.modules[name] = new
    spec.loader.exec_module(new)
    holders = [sys.modules[PACKAGE]]
    if "vllm.v1.attention.backends.fa_utils" in sys.modules:
        holders.append(sys.modules["vllm.v1.attention.backends.fa_utils"])
    sys.modules[PACKAGE].flash_attn_interface = new
    for holder in holders:
        for key, value in list(vars(holder).items()):
            if callable(value) and getattr(value, "__module__", None) == name and hasattr(new, key):
                setattr(holder, key, getattr(new, key))
