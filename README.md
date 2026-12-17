# traffic-heat-load

Code for the paper **"Traffic-Conditioned Synthetic Heat Load for Data Centers: Suitability for Cooling Design and Model Training under Limited Real Data"** (Z. Arafat and M. Ronkin).

The code downloads the public [Alibaba microservice trace v2022](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-microservices-v2022), measures how request traffic drives CPU (heat load) at different time scales, trains and evaluates heat-load generators conditioned on traffic, and measures the thermal consequence of generator errors.

Every script states in its header what it does and when the analysis was specified, before it was run.

## Pipeline

| Step | Script | Output |
|---|---|---|
| Download and aggregate the trace (1-minute traffic and CPU) | `10_get_ms2022.py --hours 72` (main), `--hours 120 --ids data/p2_services.npz --out data/alibaba_ms2022_120h.npz` (further origins) | `data/alibaba_ms2022*.npz` |
| Select services and nodes, development / confirmation split | `20_prepare.py` | `data/p2_services.npz`, `data/p2_nodes.npz` |
| RQ1: multi-scale coupling | `21_coupling.py [--split 1]` | `results/coupling*/` |
| Node background (pipeline of the companion paper, daily period) | `22_export_nodes.py`, `02_generate.py`, `12_real_test.py`, `06_defect_benchmark.py`, `13_horizon_check.py` | `results/p2_bg_nodes*/` |
| RQ2: service heat-load generators | `23_service_generate.py`, `24_service_eval.py` | `results/services*/` |
| RQ3: thermal consequence | `25_thermal.py` | `results/services*/thermal/` |
| RQ4: traffic-to-heat chain | `26_chain.py` | `results/services*/chain/` |
| Thermal sensitivity and bootstrap intervals | `27_robustness.py` | `results/robustness/` |
| Rolling-origin replication | `28_prepare_origins.py` + `run_p2_origins.bat` | `results/services*_o2/`, `results/services*_o3/` |
| Revision: CSDI with the settings of its paper (official code, downloaded into `third_party/CSDI`) | `31_csdi.py` | `results/services*/synthetic/CSDI.npz` |
| Revision: baselines under the same null, estimator sensitivity, thermal downstream link, exchangeability | `30_revision_analysis.py`, `--all` | `results/services*/revision/`, `results/revision_combined/` |
| External check of the power and thermal assumptions on measured hosts (Ilager et al., UCC 2023; `dataset1_combined.csv` and `dataset2_combined.csv` from Zenodo, doi 10.5281/zenodo.10069401, in `data/ilager/`) | `32_ilager_validation.py --step all` | `results/ilager/` |
| Training on generated load: train on generated CPU, test on real CPU (`run_p2_tstr.bat`) | `33_tstr_services.py`, `--all` | `results/services*/tstr/`, `results/tstr_services/` |

The Windows batch files (`run_*.bat`; `run_p2_revision.bat` for the revision) run the steps in the order used for the paper. Add `--split 1` to run the confirmation half.

## Packages

- `heatgen/` contains the service data, the generators (schedule, regression, regression with i.i.d. or fGn residual, conditional DeepAR, conditional DDPM, and the cross-fitted hybrid), the adequacy criteria and the thermal model.
- `trafficfid/` contains the calibrated adequacy test and the generators of the companion paper, used for the node background and the synthetic traffic.

## Requirements

Python 3.10+ and the packages in `requirements.txt`. The neural generators run on a CUDA GPU; we used an NVIDIA Quadro P2000.

## Results

`results_summary/` contains the summary files behind the tables of the paper.

## License

MIT. The Alibaba trace and the Ilager et al. host records have their own licenses; see their repositories.
