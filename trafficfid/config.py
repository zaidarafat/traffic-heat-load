"""Shared constants of the Paper 1 / Chapter 2 experiments.

The sampling interval and the number of weeks are read from the environment so that the same code
runs on every dataset (set automatically by trafficfid.dataset_env / the run scripts):
    TF_SPD    slots per day (144 = 10 min, 96 = 15 min, 288 = 5 min)     default 144
    TF_WEEKS  number of complete weeks in the dataset                    default 40
Split: first half of the weeks trains the generators, the next quarter is the reference, the last
quarter is the real control; every evaluated series is a quarter long. For CESNET-TimeSeries24
(40 weeks) this is exactly weeks 1-20 / 21-30 / 31-40.
"""
import os

SLOTS_PER_DAY = int(os.environ.get("TF_SPD", 144))
# Paper 2 (16 Nov 2026): TF_PERIOD overrides the seasonal period ("week") in slots, so that the same
# pipeline runs on records of a few days with a daily period (node CPU: 13 days at 5 minutes, period = 1 day)
WEEK = int(os.environ.get("TF_PERIOD", 7 * SLOTS_PER_DAY))
N_WEEKS = int(os.environ.get("TF_WEEKS", 40))
EVAL_WEEKS = N_WEEKS // 4
TRAIN_WEEKS = (0, 2 * EVAL_WEEKS)
REF_WEEKS = (2 * EVAL_WEEKS, 3 * EVAL_WEEKS)
CTRL_WEEKS = (3 * EVAL_WEEKS, 4 * EVAL_WEEKS)
REPLICATES = 3
RHOS = (0.5, 0.7, 0.9)
TOL_QUANTILE = 0.95

CLASSICAL = ["IID", "SEAS-IID", "SEAS-AR1", "SEAS-fGn"]
NEURAL = ["RGAN", "TVAE", "DDPM", "DeepAR"]
PUBLISHED_GEN = ["DGAN", "Diffusion-TS"]   # original implementations, 15_published_generators.py
CONTROL = ["REAL-ctrl"]
ALL_GENERATORS = CONTROL + CLASSICAL + NEURAL + PUBLISHED_GEN
