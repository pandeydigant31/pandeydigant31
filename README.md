### I build AI for physical infrastructure.

Neural operators for thermal systems. GNNs for pipe networks. PINNs for structural mechanics. Anomaly detection for rotating machinery. Digital twins for buildings.

Every project solves a real engineering problem using physics-informed ML on public data and open-source tools.

---

#### Physical AI Portfolio

| # | Project | Domain | Technique | Key Result |
|---|---------|--------|-----------|------------|
| 1 | **[Heat Exchanger Surrogate](https://github.com/pandeydigant31/heat-exchanger-surrogate)** | Thermal-fluid | Fourier Neural Operator | 0.15°C MAE, 7x speedup |
| 2 | **[Wind Turbine Anomaly Detector](https://github.com/pandeydigant31/wind-turbine-anomaly-detector)** | Renewable energy | Autoencoder | ROC-AUC 0.999 |
| 3 | **[Cantilever Beam PINN Solver](https://github.com/pandeydigant31/beam-pinn-solver)** | Structural mechanics | Physics-Informed NN | 0.02% error (no data) |
| 4 | **[Building Energy Digital Twin](https://github.com/pandeydigant31/building-energy-twin)** | HVAC / Built environment | Hybrid physics-ML | R²=0.970 + [live dashboard](https://building-energy-twin.streamlit.app) |
| 5 | **[Pipe Network GNN](https://github.com/pandeydigant31/pipe-network-gnn)** | Water infrastructure | Graph Neural Network | 0.10m MAE on pressure |
| 6 | **[Bearing RUL Predictor](https://github.com/pandeydigant31/bearing-rul-predictor)** | Rotating machinery | CNN-LSTM + signal processing | RMSE 0.149 on RUL |

---

#### What ties these together

Each project demonstrates a different physics-informed ML technique on a different physical domain:

- **Neural operators** (FNO) learn function-to-function mappings for thermal systems
- **PINNs** solve PDEs without any training data — just physics + boundary conditions
- **GNNs** respect network topology for infrastructure systems
- **Hybrid physics-ML** models combine first principles with data-driven correction
- **Signal processing + deep learning** extracts physics-based features for prognostics
- **Autoencoders** learn multivariate normal operating envelopes for anomaly detection

Built with: PyTorch, PyTorch Geometric, CoolProp, WNTR, SciPy, Streamlit
