# AI assistance and source provenance

AI assistance was used to implement, review and test the code and to investigate
ranking methods. The implementation uses the provided course harness and
standard NumPy, PyTorch and LightGBM APIs. Core rank-fusion and neural training
logic lives in this repository; source comments retain method attribution.

Research code includes optional native exporters for XGBoost and symmetric
tree rankers. Those libraries are offline research dependencies, not required
by the main inference interface. Detailed development records are kept in the
local archive and are not part of this code-only repository.
