"""Request-local targets carried through vLLM SamplingParams.extra_args."""

from dataclasses import asdict, dataclass, fields
from math import isfinite

from headroom.types import WorkloadClass


@dataclass(frozen=True, slots=True)
class ServiceTargets:
    workload_class: str
    ttft_slo_s: float
    ttfat_slo_s: float | None
    tpot_slo_s: float
    e2e_slo_s: float

    def __post_init__(self):
        WorkloadClass(self.workload_class)
        for name in DEADLINES:
            value = getattr(self, name)
            if value is None and name == "ttfat_slo_s":
                continue
            if type(value) not in (float, int) or not isfinite(value) or value <= 0:
                raise ValueError(f"Invalid {name}: expected positive finite seconds")

    def extra_args(self):
        return {"headroom": asdict(self)}

    @classmethod
    def from_item(cls, item):
        category = WorkloadClass(item["workload_class"]).value
        values = dict(zip(DEADLINES, DEFAULTS[category], strict=True))
        return cls(category, **{k: item.get(k, v) for k, v in values.items()})

    @classmethod
    def from_view(cls, view):
        return cls(
            view.workload_class, view.ttft_slo_s, view.ttfat_slo_s, view.tpot_slo_s, view.e2e_slo_s
        )

    @classmethod
    def from_request(cls, request):
        params = getattr(request, "sampling_params", None)
        extra = getattr(params, "extra_args", None) or {}
        if "headroom" not in extra:
            return INTERACTIVE
        data = extra["headroom"]
        if (
            not isinstance(data, dict)
            or "workload_class" not in data
            or set(data) - {"workload_class", *DEADLINES}
        ):
            raise ValueError("Invalid headroom request metadata")
        return cls.from_item(data)


DEADLINES = tuple(f.name for f in fields(ServiceTargets) if f.name != "workload_class")
DEFAULTS = {
    "interactive": (0.6, 0.6, 0.05, 5.0),
    "reasoning": (1.5, 18.0, 0.06, 28.0),
    "long_context": (2.5, 2.5, 0.06, 22.0),
    "shared_prefix": (1.0, 1.0, 0.05, 7.0),
}
INTERACTIVE = ServiceTargets("interactive", *DEFAULTS["interactive"])
