"""Teaching data and biostatistical inference for proportions and rates."""

__version__ = "0.1.0a1"

from .asym_check import AsymCheck, asym_check
from .glm_gof import glm_gof
from .agreement import agreement_test
from .association import assoc_test
from .contingency import (NominalAssociation, HypoTest, indep_test,
                          nominal_assoc)
from .stratified_odds import or_stratified_ci, or_stratified_test
from .ordinal import OrdinalAssociation, ordinal_assoc
from .paired import (or_paired_ci, or_paired_test, prop_paired_ci,
                     prop_paired_test, rr_paired_test)
from .homogeneity import or_homogeneity_test
from .odds_ratio import or_2x2_ci
from .proportions import prop_1s_ci, prop_2s_ci, prop_test
from .two_sample_tests import or_2x2_test, rr_2x2_test
from .rates import rate_1s_ci, rate_2s_ci, rate_test
from .risk_ratio import rr_2x2_ci
from .power import PowerCalc, power_p1s_test, power_p2s_test
from .rate_power import power_r1s_test, power_r2s_test
from .trend import trend_test
from .meta import MetaAnalysis, meta
from .roc import (ROCCurve, roc_auc, roc_auc_ci, roc_auc_test, roc_curve,
                  roc_curve_test)
from .results import ConfInterval
from .datasets import data

__all__ = ["ConfInterval", "NominalAssociation",
           "AsymCheck", "MetaAnalysis", "asym_check", "meta",
           "glm_gof",
           "PowerCalc", "power_p1s_test", "power_p2s_test", "trend_test",
           "power_r1s_test", "power_r2s_test",
           "agreement_test",
           "assoc_test",
           "OrdinalAssociation", "ordinal_assoc",
           "prop_test", "rr_2x2_test", "or_2x2_test",
           "HypoTest", "data", "indep_test", "nominal_assoc",
           "or_2x2_ci", "or_stratified_ci", "or_stratified_test",
           "or_paired_ci",
           "or_paired_test", "prop_paired_ci", "prop_paired_test",
           "rr_paired_test", "or_homogeneity_test", "prop_1s_ci", "prop_2s_ci",
           "rate_1s_ci", "rate_2s_ci", "rate_test", "rr_2x2_ci",
           "ROCCurve", "roc_curve", "roc_auc", "roc_auc_ci", "roc_auc_test",
           "roc_curve_test"]
