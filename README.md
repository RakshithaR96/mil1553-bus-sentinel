# MIL-STD-1553B Bus Sentinel

[![CI](https://github.com/RakshithaR96/mil1553-bus-sentinel/actions/workflows/ci.yml/badge.svg)](https://github.com/RakshithaR96/mil1553-bus-sentinel/actions/workflows/ci.yml)

A passive intrusion and health monitor for MIL-STD-1553B avionics data buses.
It learns what normal bus traffic looks like, then detects **flooding, replay,
spoofed remote-terminal responses and rogue bus-controller commands** using
protocol-aware rules plus a lightweight anomaly model sized for an embedded
monitor.

![Detection timeline](docs/detection_timeline.png)

## Why

MIL-STD-1553B was designed in the 1970s for determinism and reliability, not
security: there is no authentication, and any device on the bus can issue
commands or answer for another terminal. A passive monitor can still spot
attacks, because 1553 traffic is so predictable. Schedules are fixed, rates
are known, and every terminal has a characteristic response timing.

## What it does

```
 Synthetic traffic          Attack injection            Detectors (trained on clean traffic only)
┌──────────────────┐       ┌──────────────────┐        ┌───────────────────────────────────────────┐
│ BC schedule in   │       │ flood            │        │ schedule   unknown transfers, mode codes, │
│ 50 Hz minor      │──────▶│ replay           │───────▶│            status address mismatch        │
│ frames, counters,│       │ spoofed response │        │ freshness  stale / duplicated counters    │
│ RT response time │       │ BC impersonation │        │ timing     per-RT response-time profile   │
└──────────────────┘       └──────────────────┘        │ rate       per-transfer rate envelope     │
                                                       │ ml_window  k-NN novelty model over        │
                                                       │            100 ms window statistics       │
                                                       └───────────────────────────────────────────┘
```

| Module | Role |
|---|---|
| `protocol.py` | Command, status and data words; encode/decode; message timing |
| `traffic.py` | Deterministic bus-controller schedule with rolling counters and per-terminal response timing |
| `attacks.py` | Four attack injectors that label their traffic for evaluation |
| `detect.py` | Four rule-based detectors and one unsupervised window model |
| `evaluate.py` | Window-level detection rate and false-alarm count |
| `demo.py` | End-to-end scenario and timeline plot |
| `edge.py` | ONNX export of the window model and an ONNX Runtime scorer |
| `bench.py` | Export, parity check against scikit-learn, latency benchmark |

## Results

The demo trains on 120 s of clean traffic, then monitors 60 s of new traffic
(different random seed) containing all four attacks. It scores at the level of
100 ms windows: the share of attack windows that raised an alert, and alerts
raised on clean windows.

| Detector | flood | replay | spoofed_response | bc_impersonation | False alarms |
|---|---|---|---|---|---|
| schedule | 0% | 0% | 10% | 100% | 0 / 445 |
| freshness | 100% | 100% | 0% | 0% | 0 / 445 |
| timing | 0% | 0% | 98% | 0% | 0 / 445 |
| rate | 100% | 0% | 0% | 0% | 0 / 445 |
| ml_window | 100% | 100% | 100% | 100% | 0 / 445 |
| combined | 100% | 100% | 100% | 100% | 0 / 445 |

Each rule detector covers the attack it was designed for, plus some overlap.
For example, flooding repeats a transfer, so its duplicated counters also
trip the freshness check. The window model covers all four with one
mechanism.

## Edge deployment (ONNX)

The window model exports to a self-contained ONNX file. It's a hand-built
graph of 11 standard operators: standardise, distances to the stored clean
windows, the k smallest, their mean, and a threshold. The clean reference
windows are embedded as a constant, so the file is the entire model. Any
device with ONNX Runtime can run it, with no Python ML stack needed.

```bash
python -m bus_sentinel.bench --out models/window_model.onnx
```

| Check | Result |
|---|---|
| Model size | 29 KiB (1,200 reference windows) |
| Max score difference vs scikit-learn | 2.1e-05 |
| Anomaly decisions identical | Yes (600 of 600 windows) |
| scikit-learn latency, 1 window (p50 / p99) | 316 / 834 µs |
| ONNX Runtime latency, 1 window (p50 / p99) | 56 / 116 µs |

Measured on a cloud x86 vCPU with ONNX Runtime limited to one thread. A
window is 100 ms long, so inference takes well under 0.1% of the time
budget. Embedded ARM numbers are still to come (see roadmap).

## Quick start

```bash
pip install -r requirements.txt
python -m bus_sentinel.demo --plot docs/detection_timeline.png
pytest
```

## Design notes

- **Clean-only training.** No detector sees attack examples. Real systems
  rarely have labelled attack data, but they always have recordings of normal
  operation.
- **Why k-NN rather than an Isolation Forest.** Several window features, such
  as the stale-counter fraction, are exactly zero on clean traffic. Tree
  ensembles cannot split on a feature that never varied in training, so they
  are blind to it. A distance model on standardised features (with
  standard-deviation floors) still reacts. The model stores about 1,200
  six-dimensional training points, small enough for an embedded target.
- **Response timing as a fingerprint.** A device impersonating a terminal
  answers with a slightly different response time. The timing detector learns
  a per-terminal profile and flags responses beyond 6σ.

## Limitations

- All traffic is **synthetic**. The schedule, terminal addresses and data are
  invented, and not derived from any real system or interface control
  document.
- Electrical effects (Manchester encoding, bus A/B switchover, noise,
  retries) are not modelled, so real traffic will be noisier than this and
  thresholds will need tuning.
- The window model's features encode protocol knowledge (counter freshness,
  schedule membership). Its strong results show what such features make
  possible, not that a generic model would do as well on raw bytes.
- The attacker is not adaptive. A careful adversary could match rates and
  timing more closely.

## Roadmap

- [x] Export the window model to ONNX and verify parity with scikit-learn
- [ ] Benchmark ONNX Runtime inference on an ARM board (Raspberry Pi / Zynq)
- [ ] Generate traffic through [deterministic-message-bus](https://github.com/RakshithaR96/deterministic-message-bus) as the scheduling engine
- [ ] Model bus A/B redundancy, message errors and retries
- [ ] Stealthier attacks: rate-matched flooding, timing-matched spoofing
- [ ] Streaming mode: detect message by message instead of on recorded traffic

## License

MIT
