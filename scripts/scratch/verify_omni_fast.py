from quant.research.strategy_library import run_strategy
import json

# Run with fewer bars to speed up verification
res = run_strategy("omni_alpha", "PORTFOLIO", bars=1000)
print(json.dumps(res, indent=2))
