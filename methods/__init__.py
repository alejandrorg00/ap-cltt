from methods.action_predictive_ssl import ActionPredictiveSSL
from methods.action_aware_ssl import ActionAwareSSL
from methods.linear_eval import OnlineLinearEval
from methods.ssl import SSL

MODULES = {
    "action_predictive": ActionPredictiveSSL,
    "action_aware": ActionAwareSSL,
    "ssl": SSL,
    "linear_eval": OnlineLinearEval,
}