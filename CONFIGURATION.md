# Configuration

Two layers:
1. `Settings` (environment variables, `CMMU_*` and bare aliases) controls subsystem defaults.
2. `RuntimeConfig` configures the public SDK. It can be built from a dict, JSON/YAML file, or `Settings`.

```python
from cognitive_mmu import RuntimeConfig
config = RuntimeConfig.from_file("cognitive_mmu.json")
print(config.version, config.schema_version, config.trust_retrieval_policy)
```

All values are validated. Unsupported versions, invalid policies or non-positive
budgets raise `RuntimeConfigurationError`. v0.1–v0.9 variable names remain.
