from quant.research.strategy_library import run_strategy
import json

res = run_strategy("omni_alpha", "PORTFOLIO")
print(json.dumps(res, indent=2))
