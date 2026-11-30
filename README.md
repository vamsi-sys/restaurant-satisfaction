# Restaurant Customer Satisfaction Analytics

Give it a restaurant or CCTV recording (of any length) and it will:

- **find every face** in every frame,
- **recognise who is who**, so one customer keeps **one ID** for the whole video, even after leaving and coming back,
- **read each customer's facial expression** and mark them **green (Satisfied)**, **orange (Neutral)** or **red (Dissatisfied)**,
- **lock the verdict** once it is clear, so the colour does not flicker,
- write an **annotated video** and **CSV reports** you can analyse further.

Everything runs locally on **OpenCV + NumPy only**. There is no TensorFlow or PyTorch to install, which also makes it
friendlier to locked-down company PCs.

> **Read [Privacy and responsible use](#privacy-and-responsible-use) before pointing this at real customers.**

---

## How it works

```mermaid
flowchart LR
    V[Video file or live stream] --> D[1. Detect faces<br/>every frame]
    D --> T[2. Track faces<br/>frame to frame]
    T --> R[3. Recognise<br/>who is this?]
    R --> E[4. Read expression<br/>until verdict is locked]
    E --> O[5. Draw boxes + summary panel]
    O --> A[annotated.mp4]
    R --> C[(timeline.csv<br/>identities.csv<br/>summary.json)]
```

| Step | Module | What it does |
|---|---|---|
| 1 | `detection.py` | YuNet finds faces on **every** frame (optionally also on zoomed tiles for far-away faces) and drops obvious false alarms. |
| 2 | `tracking.py` | Links a face to the same face in the previous frame using position. A face must be seen repeatedly before it counts, and a lost face is remembered for a few seconds. |
| 3 | `recognition.py`, `identity.py` | SFace turns a face into a 128-number fingerprint. Fingerprints are compared with everyone seen so far: a close match reuses that person's ID, otherwise a new ID is created. |
| 4 | `emotion.py`, `verdict.py` | FER+ scores eight expressions. Readings are averaged, and once a person looks clearly satisfied or dissatisfied several times in a row, the verdict is **locked for good**. |
| 5 | `overlay.py`, `report.py` | Coloured boxes, a live summary panel (top-right) and the CSV/JSON reports. |

**Tracking vs. recognition.** Tracking answers *"is this the same box as a moment ago?"* (seconds, uses position).
Recognition answers *"which person is this?"* (minutes or hours, uses the face itself). Keeping them separate is what
lets someone walk out, return ten minutes later and still be the same customer.

All timing uses **video time** (frame number / fps), not the computer's clock, so results are identical whether a file
is processed quickly or slowly.

---

## Quick start

**Windows**

```
git clone https://github.com/<your-username>/restaurant-satisfaction.git
cd restaurant-satisfaction
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
python -m satisfaction.models
python -m satisfaction --sources path\to\restaurant_video.mp4
```

**Linux / macOS**

```
git clone https://github.com/<your-username>/restaurant-satisfaction.git
cd restaurant-satisfaction
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python -m satisfaction.models
python -m satisfaction --sources path/to/restaurant_video.mp4
```

`python -m satisfaction.models` downloads three small ONNX model files (about 70 MB in total) into `models/`.
Python 3.9 or newer is required.

---

## Usage

```
python -m satisfaction --sources lunch_rush.mp4
python -m satisfaction --sources cam1.mp4 cam2.mp4 --preset max-recall --save-faces
python -m satisfaction --sources 0 --show
python -m satisfaction --sources rtsp://user:pass@10.0.0.5/stream1
python -m satisfaction --sources long_recording.mp4 --preset fast --output-width 960
python -m satisfaction --sources long_recording.mp4 --start 600 --end 900
```

| Option | Meaning |
|---|---|
| `--sources` | One or more video files, webcam numbers (`0`, `1`) or `rtsp://` URLs. Several sources run one after another. |
| `--preset` | `fast`, `balanced` (default) or `max-recall` (finds smaller / farther faces, slower). |
| `--show` | Live preview window. Press **Q** to stop. Needs the normal `opencv-python` package. |
| `--save-faces` | Save one photo per person. **Off by default** because it stores biometric images. |
| `--two-color` | Count Neutral as Satisfied, so boxes are only green or red. |
| `--start`, `--end` | Process only part of a file (seconds). |
| `--start-time` | Real clock time of the first frame, `"2026-11-24 12:00:00"`, used for the CSV timestamps. |
| `--output-width` | Shrink the saved video (smaller files for long recordings). |
| `--lock-after` | Readings in a row that lock a verdict (default 3, `0` = never lock). |
| `--det-threshold`, `--min-face`, `--tiles`, `--det-scale`, `--match-threshold` | Advanced tuning, see [Tuning](#tuning). |

For several **live** cameras at the same time, start one process per camera.

---

## Output files

Each source gets its own folder, for example `outputs/CAM_01_lunch_rush/`:

| File | Contents |
|---|---|
| `annotated.mp4` | The video with coloured face boxes (`ID 3 \| Satisfied`) and the summary panel. |
| `timeline.csv` | A snapshot every 2 video seconds: `timestamp, video_time_s, camera_id, identity_id, people_now, raw_emotion, satisfaction_status`. |
| `identities.csv` | One row per distinct person: first/last seen, seconds visible, final verdict, whether the verdict is locked, whether their face was clear enough to be recognised later. |
| `summary.json` | Headline numbers: unique customers, satisfied / neutral / dissatisfied / undecided, processing time. |
| `faces/` | One photo per person. Only with `--save-faces`. |

---

## Working with long videos

- Files are streamed **frame by frame** and nothing accumulates in memory, so a multi-hour recording is fine.
- A file is processed **as fast as the computer allows**. The console prints progress, speed and an ETA every few seconds.
- Speed depends on resolution, preset and CPU, and it is **not** benchmarked here. Test a short slice first (for example `--start 0 --end 60`) to
  see the frames-per-second on your machine, then estimate the total. `--preset fast`, a lower-resolution export or `--output-width` all help.
- `Ctrl+C` is safe: the video and reports collected so far are still finalised.
- `--output-width 960` makes the saved video much smaller.

---

## Getting the best recall

"Every face, without missing one" is the goal, but no face detector can promise it. Be realistic about what is findable:

**Will be found:** faces that are reasonably large (roughly 30 px wide or more), reasonably lit, and not heavily turned away.

**Will be missed or unreliable:** the back of a head, faces hidden behind objects or hands, masks, strong profile views, and very small or blurry faces.
Recognition needs a bigger, more frontal face (about 48 px or more) than detection does. People whose face never gets that clear
are still counted, as "anonymous" customers (`recognisable = False` in `identities.csv`), but cannot be re-recognised if they return.

What helps most, in order:

1. **Camera placement.** A camera at table height, facing the seats, beats a ceiling camera. This matters more than any setting.
2. **Resolution.** Use 1080p or better, and avoid heavy compression.
3. **`--preset max-recall`.** Lowers thresholds and also scans zoomed tiles for far-away faces. Slower, and it may add a few false alarms.
4. **Review the results.** Use `--save-faces` and look through `faces/` and `identities.csv`. A person-by-person check is the honest way to confirm nothing important was missed or duplicated.

---

## Accuracy and limitations

- **A facial expression is not satisfaction with the food.** The model reads expression only. A neutral face while eating is normal, and
  looking down at a phone is often read as "sad". Treat results as a rough signal in aggregate, not a verdict about any individual.
- The expression model (FER+) was trained on public face datasets and may perform differently across lighting, camera angles, age and
  skin tone. Measure it on **your** footage before you rely on it.
- A locked verdict is permanent by design. If you see wrongly locked verdicts, raise `--lock-after` (for example 5).
- Face recognition can still occasionally merge two similar-looking people or split one person into two. Tune `--match-threshold`
  (higher = stricter = fewer merges, more splits).
- **How to measure accuracy properly:** pick a few short clips, label by hand who is present and what their mood is, run the tool, and compare
  with `identities.csv`. Adjust thresholds based on those numbers rather than on a feeling.

---

## Privacy and responsible use

Face **recognition** processes biometric data, which many places regulate strictly (for example GDPR in the EU or the DPDP Act in India).
This is not legal advice. Check the rules that apply to you and, for real deployments, talk to your legal or privacy team.

Good practice built into the project:

- Fingerprints (embeddings) live **in memory only** and are discarded when a run ends. They are never written to disk.
- Face photos are saved **only** with `--save-faces`.
- Output folders and videos are excluded from Git by `.gitignore`. **Never commit footage of real people.**

Good practice that is up to you:

- Tell customers that cameras and analytics are in use, and get consent where the law requires it.
- Keep results aggregated (counts, trends). Do not use the output to make decisions about named individuals.
- Delete footage and outputs when you no longer need them.

---

## Tuning

Every threshold lives in [`satisfaction/config.py`](satisfaction/config.py) with a comment next to it. The ones people change most:

| Setting | Default | Raise it to | Lower it to |
|---|---|---|---|
| `det_threshold` | 0.70 | remove false boxes | find more faces |
| `min_face_px` | 28 | ignore tiny faces | find smaller faces |
| `confirm_hits` / `confirm_window` | 6 / 10 | suppress flicker ghosts | confirm faces faster |
| `match_threshold` | 0.363 | stop merging look-alikes | stop splitting one person into two |
| `max_age_s` | 3.0 | tolerate longer occlusions | forget lost faces sooner |
| `lock_after` | 3 | lock only on stronger evidence | lock faster |

---

## Project layout

```
restaurant-satisfaction/
├── satisfaction/
│   ├── cli.py          command-line interface
│   ├── config.py       every tunable setting + presets
│   ├── models.py       finds / downloads the ONNX models
│   ├── video.py        reading files and live streams, writing the video
│   ├── detection.py    face detection (YuNet), optional person gate
│   ├── tracking.py     frame-to-frame tracking
│   ├── recognition.py  face fingerprints (SFace)
│   ├── identity.py     who-is-who gallery
│   ├── emotion.py      expression model (FER+)
│   ├── verdict.py      expression readings -> locked verdict
│   ├── overlay.py      boxes and summary panel
│   ├── report.py       CSV / JSON / face photos
│   └── pipeline.py     ties everything together, runs a whole video
├── tests/              unit tests with stand-in models
├── models/             downloaded model files (not committed)
├── requirements.txt
└── LICENSE
```

---

## Testing

```
python -m pip install -r requirements-dev.txt
python -m pytest
```

The tests use simple stand-in models, so they run in seconds without any downloads. They check the **logic**: tracking, ghost suppression,
re-recognising someone who leaves and returns, verdict locking, and that every output file is written.
They do **not** measure how accurate the real neural networks are on your footage. Use the evaluation tips above for that.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Model '...' is missing` | The automatic download failed. Open the link printed in the message in a browser and save the file to the path shown (inside `models/`). |
| `cv2.imshow` error or no preview window | Install the normal package: `python -m pip uninstall opencv-python-headless` then `python -m pip install opencv-python`. |
| `pip.exe` is blocked by a security policy | Use `python -m pip ...` instead of `pip ...`. |
| Faces are missed | Try `--preset max-recall`, a higher-resolution video, or lower `--det-threshold`. |
| The same person gets two IDs | Lower `--match-threshold` slightly (for example 0.30) or raise `max_age_s`. |
| Two people share one ID | Raise `--match-threshold` (for example 0.45). |
| Too many boxes on non-faces | Raise `--det-threshold` or add `--person-gate` (needs `pip install ultralytics`). |

---

## Roadmap

- Dashboard (Streamlit + Plotly) for occupancy, satisfaction rate and table-level views
- Table / zone mapping with polygon regions
- Re-recognising customers *across* cameras
- Resume an interrupted long run
- Benchmark script with labelled clips

---

## Acknowledgements

Built on [OpenCV](https://opencv.org/) and the models from the [OpenCV Zoo](https://github.com/opencv/opencv_zoo)
(YuNet face detection, SFace face recognition) and the [ONNX Model Zoo](https://github.com/onnx/models) (FER+ emotion recognition).
Please check each model's own license before commercial use.

## License

MIT, see [LICENSE](LICENSE).
