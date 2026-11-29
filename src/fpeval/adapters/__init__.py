"""Built-in target-model adapters."""

from .base import ModelAdapter, adapter_names, create_adapter, regime, register_adapter
from . import anomalyclip as _anomalyclip  # noqa: F401
from . import aaclip as _aaclip  # noqa: F401
from . import moeclip as _moeclip  # noqa: F401
from . import adaclip as _adaclip  # noqa: F401
from . import faprompt as _faprompt  # noqa: F401
from . import crane as _crane  # noqa: F401
from . import aprilgan as _aprilgan  # noqa: F401
from . import tipsomaly as _tipsomaly  # noqa: F401
from . import fbclip as _fbclip  # noqa: F401
from . import vcpclip as _vcpclip  # noqa: F401
from . import filo as _filo  # noqa: F401
from . import bayespfl as _bayespfl  # noqa: F401
from . import afclip as _afclip  # noqa: F401
from . import cops as _cops  # noqa: F401
from . import mrad as _mrad  # noqa: F401
from . import winclip as _winclip  # noqa: F401
from . import winclip_accurate as _winclip_accurate  # noqa: F401
from . import subspacead as _subspacead  # noqa: F401
from . import inpformer as _inpformer  # noqa: F401
from . import fade as _fade  # noqa: F401
from . import inctrl as _inctrl  # noqa: F401
from . import univad as _univad  # noqa: F401
from . import dictas as _dictas  # noqa: F401
from . import anovl as _anovl  # noqa: F401
from . import kagprompt as _kagprompt  # noqa: F401
from . import promptad as _promptad  # noqa: F401
from . import rempad as _rempad  # noqa: F401
from . import iipad as _iipad  # noqa: F401
from . import multiads as _multiads  # noqa: F401
from . import musc as _musc  # noqa: F401
from . import rareclip as _rareclip  # noqa: F401
from . import pilot as _pilot  # noqa: F401
from . import iqeclip as _iqeclip  # noqa: F401
from . import madclip as _madclip  # noqa: F401

__all__ = ["ModelAdapter", "adapter_names", "create_adapter", "regime", "register_adapter"]
