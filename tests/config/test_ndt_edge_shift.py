"""Tests for the ``ndt_edge_shift`` model-config declaration.

``"ndt_edge_shift": {"param": p, "scale": s}`` declares that a model's
response-time support starts at ``t - s * p``; a config without the key
declares no finite edge below ``t`` (its support starts at ``t`` unless the
kernel has no lower edge, as ``KDE_NO_DISPLACE_T`` records). These tests
check the declarations against the
simulators, and that the builder and validators carry and police the key.
"""

import math

import pytest

from ssms.basic_simulators.simulator import OMISSION_SENTINEL, simulator
from ssms.config import KDE_NO_DISPLACE_T, ModelConfigBuilder, model_config
from ssms.config._modelconfig import _validate_configs, get_model_config
from ssms.config._modelconfig.validation import (
    get_invalid_ndt_edge_shift_configs,
    get_ndt_edge_shift_errors,
)

N_SAMPLES = 3000
RANDOM_STATE = 7
TOL = 1e-9

# The one declaration shipped today: non-decision time t + U(-st, st).
UNIFORM_ST_DECLARATION = {"param": "st", "scale": 1.0}
DECLARING_MODELS = sorted(
    name for name, cfg in get_model_config().items() if "ndt_edge_shift" in cfg
)
PLAIN_MODELS = [
    "ddm",
    "ddm_sdv",
    "angle",
    "weibull",
    "levy",
    "ornstein",
    "race_3",
    "lca_3",
    "ddm_seq2_no_bias",
    "gamma_drift",
]
# Positions in [0, 1] of each parameter's bound range; unlisted params sit mid-box.
# The corner (t at its lower bound, the shift parameter at its upper bound) is
# where the simulator emits RTs below t; a small "a" makes decisions fast so
# that the negative shift shows clearly.
EDGE_PARAMETER_SETS = [
    {},
    {"t": 0.9, "st": 0.9},
    {"t": 0.0, "st": 1.0},
    {"t": 0.0, "st": 1.0, "a": 0.0},
]
# Non-vacuity is proven at the a-lower corner only: with fast decisions
# hundreds of RTs fall below t, whereas at the plain corner a handful do and
# the count depends on the RNG stream.
A_LOWER_CORNER = EDGE_PARAMETER_SETS[3]


def _resolve(bound, theta):
    """Resolve a bound that names another parameter (e.g. ``"st": (1e-3, "t")``)."""
    return theta[bound] if isinstance(bound, str) else bound


def _theta_in_box(cfg, **positions):
    """Build a parameter set from ``param_bounds_dict``.

    Each parameter sits at ``positions[param]`` (a fraction in [0, 1]) of its
    bound range, defaulting to the middle of the box.
    """
    theta = {}
    for param in cfg["params"]:
        lower, upper = (_resolve(b, theta) for b in cfg["param_bounds_dict"][param])
        theta[param] = lower + positions.get(param, 0.5) * (upper - lower)
    return theta


def _valid_rts(model, theta):
    """Simulate ``model`` at ``theta`` and return the RTs that are not omissions."""
    result = simulator(
        model=model, theta=theta, n_samples=N_SAMPLES, random_state=RANDOM_STATE
    )
    rts = result["rts"][result["rts"] != OMISSION_SENTINEL]
    assert rts.size > 0
    return rts


class TestDeclaredEdge:
    """Models that declare the key really have RTs starting at t - scale * param."""

    def test_declaring_models_are_the_uniform_st_family(self):
        """Only the t + U(-st, st) simulators (and the full_ddm2 alias) declare it."""
        assert DECLARING_MODELS == [
            "ddm_st",
            "full_ddm",
            "full_ddm2",
            "full_ddm_lan",
            "full_ddm_rv",
        ]

    @pytest.mark.parametrize("model", DECLARING_MODELS)
    def test_declaration_is_t_minus_st(self, model):
        """Each declaring model pins the edge to exactly t - st."""
        assert model_config[model]["ndt_edge_shift"] == UNIFORM_ST_DECLARATION

    @pytest.mark.parametrize("model", DECLARING_MODELS)
    def test_rts_never_fall_below_declared_edge(self, model):
        """min(rt) >= t - scale * param for every parameter set, corner included."""
        cfg = model_config[model]
        shift = cfg["ndt_edge_shift"]
        for positions in EDGE_PARAMETER_SETS:
            theta = _theta_in_box(cfg, **positions)
            edge = theta["t"] - shift["scale"] * theta[shift["param"]]
            assert _valid_rts(model, theta).min() >= edge - TOL, positions

    @pytest.mark.parametrize("model", DECLARING_MODELS)
    def test_corner_emits_rts_below_t(self, model):
        """The declaration is not vacuous: at the corner the simulator goes below t."""
        cfg = model_config[model]
        theta = _theta_in_box(cfg, **A_LOWER_CORNER)
        assert _valid_rts(model, theta).min() < theta["t"]

    @pytest.mark.parametrize("model", DECLARING_MODELS)
    def test_corner_rts_reach_the_declared_edge(self, model):
        """The declared scale is tight, not merely a safe lower bound.

        At the a-lower corner the fastest RTs land within 0.05-0.09 * st of the
        true edge t - st, so they come within 0.2 * param of the declared edge
        only if the scale is at most ~20% too large (too small fails the
        lower-bound check).
        """
        cfg = model_config[model]
        shift = cfg["ndt_edge_shift"]
        theta = _theta_in_box(cfg, **A_LOWER_CORNER)
        width = theta[shift["param"]]
        edge = theta["t"] - shift["scale"] * width
        assert _valid_rts(model, theta).min() - edge < 0.2 * width


class TestUndeclaredSupportStartsAtT:
    """Plain models (no key, bounded kernel) have RTs that start at t."""

    @pytest.mark.parametrize("model", PLAIN_MODELS)
    def test_plain_model_rts_start_at_t(self, model):
        """No key in the config, and min(rt) >= t for a mid-box parameter set."""
        cfg = model_config[model]
        assert "ndt_edge_shift" not in cfg
        theta = _theta_in_box(cfg)
        assert _valid_rts(model, theta).min() >= theta["t"] - TOL


def _goes_below_t(model):
    """Probe ``model`` at the a-lower corner; True if any RT falls below t.

    The corner (t and a at their lower bounds, st at its upper bound) gives
    fast decisions and the widest uniform shift, so a t + U(-st, st) model
    shows RTs below t here even when its mid-box RTs never do.
    """
    cfg = model_config[model]
    theta = _theta_in_box(cfg, **A_LOWER_CORNER)
    return bool(_valid_rts(model, theta).min() < theta["t"] - TOL)


UNDECLARED_T_MODELS = sorted(
    name
    for name, cfg in get_model_config().items()
    if "t" in cfg["params"] and "ndt_edge_shift" not in cfg
)


class TestRegistryWideSupportEdge:
    """Every registered model with t either starts at t or declares its edge."""

    @pytest.mark.parametrize("model", UNDECLARED_T_MODELS)
    def test_undeclared_model_rts_start_at_t(self, model):
        """No undeclared model goes below t, except kernels with no lower edge."""
        if model_config[model]["name"] in KDE_NO_DISPLACE_T:
            pytest.skip("kernel has no lower edge; exempt via KDE_NO_DISPLACE_T")
        assert not _goes_below_t(model)

    @pytest.mark.parametrize("model", DECLARING_MODELS)
    def test_probe_flags_declaring_models(self, model):
        """The probe is not vacuous: run as if undeclared, every declarer fails it."""
        assert _goes_below_t(model)

    def test_st_implies_declaration_or_exemption(self):
        """A config with st declares its edge or is listed in KDE_NO_DISPLACE_T."""
        offenders = [
            name
            for name, cfg in get_model_config().items()
            if "st" in cfg["params"]
            and "ndt_edge_shift" not in cfg
            and cfg["name"] not in KDE_NO_DISPLACE_T
        ]
        assert offenders == []


class TestKdeConsistency:
    """The KDE label estimator must not displace t for any declaring model."""

    def test_declaring_models_are_in_kde_no_displace_t(self):
        """Checked by config name, which is how lan_mlp consults KDE_NO_DISPLACE_T."""
        for model in DECLARING_MODELS:
            assert model_config[model]["name"] in KDE_NO_DISPLACE_T


class TestBuilderPlumbing:
    """ModelConfigBuilder carries and validates the key."""

    EXPECTED = UNIFORM_ST_DECLARATION

    def test_full_ddm2_alias_inherits_declaration(self):
        """full_ddm2 shares get_full_ddm_config and so carries the key."""
        assert model_config["full_ddm2"]["ndt_edge_shift"] == self.EXPECTED

    def test_from_model_carries_declaration(self):
        """from_model keeps the key of a declaring model."""
        assert ModelConfigBuilder.from_model("ddm_st")["ndt_edge_shift"] == (
            self.EXPECTED
        )

    def test_with_deadline_keeps_declaration(self):
        """Both the with_deadline call and the _deadline suffix keep the key."""
        base = ModelConfigBuilder.from_model("ddm_st")
        assert ModelConfigBuilder.with_deadline(base)["ndt_edge_shift"] == (
            self.EXPECTED
        )
        assert ModelConfigBuilder.from_model("ddm_st_deadline")["ndt_edge_shift"] == (
            self.EXPECTED
        )

    def test_from_scratch_keeps_declaration(self):
        """from_scratch whitelists the key alongside the other optional fields."""

        def my_sim(**kwargs):
            return {}

        config = ModelConfigBuilder.from_scratch(
            name="custom_st",
            params=["v", "a", "z", "t", "st"],
            simulator_function=my_sim,
            nchoices=2,
            ndt_edge_shift=self.EXPECTED,
        )

        assert config["ndt_edge_shift"] == self.EXPECTED

    def test_validate_config_accepts_declaration(self):
        """A well-formed declaration produces no error."""
        is_valid, errors = ModelConfigBuilder.validate_config(
            ModelConfigBuilder.from_model("ddm_st")
        )

        assert is_valid is True
        assert errors == []

    @pytest.mark.parametrize(
        "ndt_edge_shift, params",
        [
            pytest.param("st", ["v", "a", "z", "t", "st"], id="not-a-dict"),
            pytest.param({"param": "st"}, ["v", "a", "z", "t", "st"], id="no-scale"),
            pytest.param({"scale": 1.0}, ["v", "a", "z", "t", "st"], id="no-param"),
            pytest.param(
                {"param": "st", "scale": 1.0, "offset": 0.0},
                ["v", "a", "z", "t", "st"],
                id="extra-key",
            ),
            pytest.param(
                {"param": "sz", "scale": 1.0},
                ["v", "a", "z", "t", "st"],
                id="param-not-in-params",
            ),
            pytest.param(
                {"param": "st", "scale": 1.0}, ["v", "a", "z", "st"], id="no-t"
            ),
            pytest.param(
                {"param": "st", "scale": -1.0},
                ["v", "a", "z", "t", "st"],
                id="negative-scale",
            ),
            pytest.param(
                {"param": "st", "scale": math.nan},
                ["v", "a", "z", "t", "st"],
                id="nan-scale",
            ),
            pytest.param(
                {"param": "st", "scale": math.inf},
                ["v", "a", "z", "t", "st"],
                id="inf-scale",
            ),
            pytest.param(
                {"param": "st", "scale": True},
                ["v", "a", "z", "t", "st"],
                id="bool-scale",
            ),
            pytest.param(
                {"param": "st", "scale": "1.0"},
                ["v", "a", "z", "t", "st"],
                id="string-scale",
            ),
            pytest.param(
                {"param": "st", "scale": 0.0},
                ["v", "a", "z", "t", "st"],
                id="zero-scale",
            ),
            pytest.param(
                {"param": "t", "scale": 1.0},
                ["v", "a", "z", "t", "st"],
                id="param-is-t",
            ),
        ],
    )
    def test_validate_config_rejects_malformed_declaration(
        self, ndt_edge_shift, params
    ):
        """Each malformed shape is reported as an ndt_edge_shift error."""

        def my_sim(**kwargs):
            return {}

        config = {
            "params": params,
            "nchoices": 2,
            "simulator": my_sim,
            "ndt_edge_shift": ndt_edge_shift,
        }

        is_valid, errors = ModelConfigBuilder.validate_config(config)

        assert is_valid is False
        assert any("ndt_edge_shift" in err for err in errors)

    @pytest.mark.parametrize(
        "ndt_edge_shift, params, expected",
        [
            pytest.param(
                {"param": "st", "scale": 1.0},
                ("v", "a", "z", "t", "st"),
                "ndt_edge_shift requires params to be a list, got tuple",
                id="params-not-a-list",
            ),
            pytest.param(
                {"param": "t", "scale": 1.0},
                ["v", "a", "z", "t", "st"],
                "ndt_edge_shift param must not be 't' itself",
                id="param-is-t",
            ),
        ],
    )
    def test_single_specific_error(self, ndt_edge_shift, params, expected):
        """These shapes yield one precise message, not misleading membership errors."""
        config = {"params": params, "ndt_edge_shift": ndt_edge_shift}

        assert get_ndt_edge_shift_errors(config) == [expected]


class TestImportTimeValidator:
    """get_invalid_ndt_edge_shift_configs maps offending configs to their errors."""

    def test_reports_offending_config_with_reasons(self):
        """A synthetic malformed config is listed with why; a well-formed one is not."""
        good = ModelConfigBuilder.from_model("ddm_st")
        bad = ModelConfigBuilder.from_model(
            "ddm_st", ndt_edge_shift={"param": "st", "scale": -1.0}
        )

        assert get_invalid_ndt_edge_shift_configs({"good": good, "bad": bad}) == {
            "bad": ["ndt_edge_shift scale must be a finite positive number, got -1.0"]
        }

    def test_registry_is_clean(self):
        """Every shipped config passes the import-time check."""
        assert get_invalid_ndt_edge_shift_configs(get_model_config()) == {}

    def test_validate_configs_raises_on_malformed_registry(self, monkeypatch):
        """_validate_configs runs the check on the registry it loads.

        It reads get_model_config from its module at call time, so patching
        the module attribute swaps in a registry whose parameter names pass
        the first check and whose only problem is the declaration. The error
        names the config and carries its reason.
        """
        bad = ModelConfigBuilder.from_model(
            "ddm_st", ndt_edge_shift={"param": "st", "scale": -1.0}
        )
        monkeypatch.setattr(
            "ssms.config._modelconfig.get_model_config", lambda: {"bad": bad}
        )

        with pytest.raises(
            ValueError, match=r"ndt_edge_shift.*'bad': \[.*finite positive number"
        ):
            _validate_configs()
