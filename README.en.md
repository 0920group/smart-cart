# Smart Cart v1 — AI Smart Cart: Self-Checkout + Person Following

[中文](README.md) | **English**

> A shopping cart that checks you out by itself and follows you around. The first runnable version of our graduation project, running on an NVIDIA Jetson AGX Orin.
>
> - **Self-checkout**: a camera recognizes each product placed in the basket and adds it to the shopping cart on a web page; the customer pays in the browser — no cashier needed.
> - **Person following**: raise your hand and the cart remembers what you look like and follows behind you; it steers around obstacles, and when it is unsure who you are it stops rather than guess.
>
> Both features share one Jetson and run independently: Part 1 covers checkout, Part 2 covers following.

| What | Where |
|---|---|
| Code, configuration, docs, product reference photos | This repository |
| Model weights (YOLO, DINOv2, OSNet) and the product feature library | Attachments of [Releases → v1.0](../../releases/tag/v1.0) |

> The web interface, terminal messages and the detailed documents under `docs/` are in Traditional Chinese.
> This README covers everything needed to install and use the system; Chinese UI labels are given with their English meaning.

---

## 0. Requirements

This is the environment we actually used. **If your versions differ, the TensorRT engines (`.engine`) must be re-exported** (see 1-7); everything else usually works as is.

| Item | Our version |
|---|---|
| Host | NVIDIA Jetson AGX Orin (aarch64) |
| OS | Ubuntu 22.04, JetPack 6 (L4T R36.4.x), TensorRT 10.3.0 |
| Docker | Docker Engine + Docker Compose v2 + NVIDIA Container Runtime (included in JetPack) |
| Checkout camera | Logitech StreamCam (USB, 1280×720@30 MJPG). Other UVC cameras work, but the recognition parameters were tuned with this one |
| Follow | Intel RealSense D435, TurtleBot3 Waffle Pi (Raspberry Pi, LDS-01 LiDAR), ROS 2 Humble |

Disk: about 0.6 GB for the clone plus weights. The first `docker compose build` downloads the vision base image (over 10 GB); an NVMe drive is recommended.

---

## 1. Self-checkout shopping

### 1-1 Set up the camera and basket

The recognition parameters and the basket region (ROI) were calibrated with the setup below. **Follow it to get results close to ours.**

- The camera looks down at the basket at an angle: lens **34.2 cm** above the table, **12 cm** horizontally from the near rim of the basket, optical axis **50°** from vertical
- A wire basket with a **white board** on the bottom
- Reference view: [docs/setup/ref_basket_white.png](docs/setup/ref_basket_white.png). The whole rim must be in frame, centered left-right, with the near rim close to the bottom edge of the image
- Tape both the camera and the basket in place. **If the basket shifts, recognition goes wrong**
- Lighting: areas with glare on the basket are not recognized; a desk lamp usually fixes this

### 1-2 Download the code and weights

```bash
git clone https://github.com/0920group/smart-cart.git smart-cart
cd smart-cart

# Download the release attachments (without the gh CLI, download these two files from the Releases page into this directory)
gh release download v1.0 -p 'checkout_models_v1.tar' -p 'SHA256SUMS'
sha256sum -c SHA256SUMS --ignore-missing      # should print: checkout_models_v1.tar: OK

tar -xf checkout_models_v1.tar                # extracts into models/ and artifacts/features/
```

After extraction you should have:

| File | Purpose |
|---|---|
| `models/pt/basket_seg_s_v4_resplit_best.engine` | Product and hand segmentation (YOLO, TensorRT 10.3.0 FP16). **This is what actually runs** |
| `models/pt/basket_seg_s_v4_resplit_best.pt`, `.onnx` | Source files of the same model, used to re-export the engine |
| `models/onnx/dinov2_base_head_run2_cap025_ep10.onnx` | Product appearance features (DINOv2-base plus our trained projection head) |
| `artifacts/features/features.pkl` | Product feature library: 19 products, 338 reference photos, built from `products/` |

### 1-3 Configure `.env`

```bash
cp .env.example .env
python3 -c "import secrets; print(secrets.token_hex(32))"   # run twice: one value for SECRET_KEY, one for AI_TOKEN
ls -l /dev/v4l/by-id/                                      # find the checkout camera
nano .env
```

| Variable | Value |
|---|---|
| `SECRET_KEY` | A long random string (used for web logins) |
| `AI_TOKEN` | Another long random string. The web page is open to the LAN; without this, anyone on the network could push items into a cart |
| `CHECKOUT_CAMERA` | Full path of the checkout camera under `/dev/v4l/by-id/`, **the one ending in `-video-index0`**. By-id paths stay the same regardless of plug-in order or reboots |

### 1-4 Start

```bash
docker compose up -d --build       # the first build takes a while
docker compose ps                  # web should be healthy, vision should be running
docker compose logs -f vision      # steady output and no errors means it works (Ctrl+C only leaves the log; the service keeps running)
```

Both containers use `restart: unless-stopped`, so they come back after the Jetson reboots.

| URL | What |
|---|---|
| `http://<jetson-ip>:8090/` | Shopping cart web page (login, cart, checkout) |
| `http://<jetson-ip>:8080/` | Recognition view (detection boxes and results) |

Find `<jetson-ip>` with `hostname -I`. Any computer or phone on the same network can open these pages.

### 1-5 Using the cart

1. Open `http://<jetson-ip>:8090/` and **register an account**. **The first account registered in the database becomes the administrator** and can open `/admin` to see products, users and the recognition log
2. After logging in you see the cart page; the small window on the right is the live recognition view
3. Put products into the basket **one at a time**. About 1 second after your hand leaves, the product appears in the cart
4. If a product is not recognized, an "unrecognized" prompt (「無法辨識」) appears: pick the product from the list, or press "not a product, ignore" (「不是商品，忽略」)
5. Taking a product out of the basket shows a removal prompt; confirm it to remove the item from the cart
6. Press "Checkout" (「結帳」) to place the order, or "Leave without buying" (「不購買，離開」)

**Operating rules (fewer mistakes if you follow them):**

- At most 3 items at a time. Put the next item in only after the previous one appears on the page (or a prompt shows up)
- Do not stack items or block other items; lay water bottles down flat
- After checkout, take everything out of the basket and **wait 30 seconds before the next customer logs in**. If an item is misrecognized while being taken out after checkout, it stays in the resend queue for 30 seconds; logging in earlier adds it to the next customer's cart
- An unpaid cart is restored at the account's next login. Clear such carts before letting other people use the system

Product names and prices are in `seed_products.py`; the web service adds any missing products to the database on startup.

**Known limitations**: not every item is recognized automatically (a prompt lets the customer pick it manually), and objects that are not in the product library can occasionally be added. Ask customers to check their cart before paying.

### 1-6 Common operations

```bash
docker compose restart vision       # apply config.yaml changes (code is mounted from the repo, no image rebuild needed)
docker compose stop vision          # stop recognition and free the camera (before alignment or recording)
docker compose down                 # stop everything; cart data lives in the cart-data volume and is kept
```

**Camera alignment** (after the basket or camera has moved): stop vision, open the red-line preview, and line the basket rim up with the red lines.

```bash
docker compose stop vision
python3 tools/camera_align.py serve --ref docs/setup/ref_basket_white.png   # open http://<jetson-ip>:8092/ in a browser
# when aligned, press Ctrl+C, then: docker compose start vision
```

The host needs `python3-opencv` and `numpy`. If your basket differs from ours or the setup is very different, recalibrate the basket region with `tools/calibrate_roi.py`; see [docs/setup/CALIBRATION.md](docs/setup/CALIBRATION.md) (Chinese) — the usage is also printed by `python3 tools/calibrate_roi.py --help`.

### 1-7 Different JetPack / TensorRT: re-export the engine

A `.engine` is tied to the TensorRT version and the GPU. If the log shows an engine loading error, or your TensorRT is not 10.3.0, re-export it from the `.pt` inside the vision container (about 5–10 minutes):

```bash
docker compose stop vision
cp models/pt/basket_seg_s_v4_resplit_best.engine models/pt/basket_seg_s_v4_resplit_best.engine.bak
docker compose run --rm --no-deps vision \
  yolo export model=models/pt/basket_seg_s_v4_resplit_best.pt format=engine half=True imgsz=640 device=0
docker compose start vision
```

The vision base image is `ultralytics/ultralytics:latest-jetson-jetpack6`, a moving tag. A future rebuild may bring a different TensorRT version, in which case re-export as well.

### 1-8 Adding a product

1. Put 15–30 background-removed photos on a white background in `products/<english-name>/` (same format as the existing folders)
2. Add the name and price in `seed_products.py`
3. Rebuild the feature library:
   ```bash
   docker compose stop vision
   docker compose run --rm --no-deps vision python3 main.py --build-library \
     --weights models/pt/basket_seg_s_v4_resplit_best.engine --source 0 --no-show
   # once it reports the library is built and starts processing frames, press Ctrl+C
   ```
4. `docker compose up -d --build web`, then `docker compose start vision`

**Do not add on-site photos with the basket in the background.** We tried; such photos "attract" other products and overall accuracy drops.

### 1-9 Trying the web page without a camera

```bash
# simulate.py does not send AI_TOKEN: for a local test, leave AI_TOKEN empty in .env
docker compose up -d web
pip install "python-socketio[client]"
SMART_CART_SERVER=http://127.0.0.1:8090 python3 simulate.py   # simulated recognition signals add items to the logged-in cart
```

### 1-10 Troubleshooting

| Symptom | Check first |
|---|---|
| `docker compose up` says `請在 .env 設定 CHECKOUT_CAMERA` (set CHECKOUT_CAMERA in .env) | `.env` is missing the value, or the camera is not plugged in (the by-id path does not exist) |
| vision keeps restarting | `docker compose logs vision`: model files missing (release attachments not extracted), engine version mismatch (see 1-7), or the camera is used by another program |
| The page opens but items are never added | Are you logged in? Does the recognition view (8080) show boxes? `AI_TOKEN` must match on both sides (it does if both use the same `.env`) |
| Items keep showing as unrecognized | Lighting (glare, too dark), basket shifted (see camera alignment in 1-6), product not in the library |
| The cart already has items right after login | An unpaid cart from before, or someone logged in less than 30 seconds after the last checkout |

---

## 2. Person following

No need to push the cart: raise your hand so the cart knows you, and it follows behind you — when you stop, it stops.

- **Raise a hand to bind**: stand in front of the car and raise a hand for about 2 seconds; the car locks onto that person. Turn around once in place so it learns both your front and back
- **Recognizes the person, not the position**: appearance features (ReID) regularly confirm it is still following the same person. After being blocked or leaving the view, the person is re-acquired only when the appearance matches well and is clearly different from bystanders
- **Obstacle avoidance**: the LiDAR watches the path ahead; the car picks a route that gets around obstacles while keeping the person in view, and when there is no way through it briefly drives blind, then looks for the person again
- **Safety first**: an independent guard on the car's Raspberry Pi stops the car if the Jetson crashes, the network drops or something is too close. When it cannot tell who is who, it stops: **losing the person is acceptable; following the wrong person is not**

Hardware: Intel RealSense D435 depth camera + TurtleBot3 Waffle Pi (Raspberry Pi, LDS-01 LiDAR), ROS 2 Humble.

The follow pipeline runs directly on the Jetson host, without Docker. Velocity commands go over ROS 2 to the Raspberry Pi on the car, where a guard decides whether to pass them to the motors. **The car moves. Before putting it on the floor, read the safety steps (dry run → wheels off the ground → on a leash) in [docs/car_demo_runbook.md](docs/car_demo_runbook.md) (Chinese).**

### 2-1 Jetson host environment

| Item | Our version |
|---|---|
| ROS 2 | Humble (`/opt/ros/humble`) |
| Python packages | torch 2.11.0, ultralytics 8.4.49, onnxruntime 1.23.2, numpy 2.2.6, OpenCV 4.13.0 |
| pyrealsense2 | 2.58.2, built from [librealsense](https://github.com/IntelRealSense/librealsense) `v2.58.2`: `-DBUILD_PYTHON_BINDINGS=ON -DFORCE_RSUSB_BACKEND=ON -DBUILD_WITH_CUDA=OFF -DCMAKE_BUILD_TYPE=Release` (takes several hours on ARM) |

### 2-2 Download the follow models

```bash
gh release download v1.0 -p 'follow_assets_v1.tar' -p 'SHA256SUMS'
sha256sum -c SHA256SUMS --ignore-missing
mkdir -p ~/follow_pipeline && tar -xf follow_assets_v1.tar -C ~/follow_pipeline
export FOLLOW_ASSETS=~/follow_pipeline
```

Contents:
- `yolo26n-pose.engine`: human keypoint detection (TensorRT 10.3.0); source file `yolo26n-pose.pt`
- `models/osnet_x0_25_reid.onnx` + `.onnx.data`: ReID appearance score; **these two files must stay together**

For a different TensorRT version, re-export: `yolo export model=yolo26n-pose.pt format=engine half=True imgsz=640 device=0`.

### 2-3 Configure and start

1. Measure the camera extrinsics and fill them into `tools/robot/car.env`. While it still contains `REPLACE_ME`, the launcher refuses to start. The end of the file lists the values from our car for reference only — **do not copy them**. Measurement steps: steps 1, 4 and 5 of [docs/car_demo_runbook.md](docs/car_demo_runbook.md) and [docs/camera_remount.md](docs/camera_remount.md) (Chinese)
2. Raspberry Pi: deploy the guard (`tools/robot/deploy_guard.sh`; run it with `--dry-run` first), then start bringup and the guard
3. Jetson:

```bash
export FOLLOW_ASSETS=~/follow_pipeline B0_REC=<recording output directory>
# if your paths differ from ours, also set: LIBREALSENSE_PY=<librealsense>/build/Release, FOLLOW_DETECTOR=<engine path>
tools/robot/session_start.sh                    # environment checks, opens tmux
tools/robot/preflight.sh; echo "exit=$?"        # last line must be FAIL 0
tools/robot/run_profile.sh demo_avoid6_slow     # the demo profile (0.10 m/s)
```

4. Stand 2–3 m in front of the car and raise your hand for about 2 seconds → the terminal prints 「已綁定」(bound) → turn around slowly in place → it prints 「建檔完成」(enrollment done) → start walking

More documentation (Chinese):
- Startup steps, on-site checklist, FAQ: [docs/follow/HANDOVER.md](docs/follow/HANDOVER.md)
- Architecture and known limitations: [docs/follow/README.md](docs/follow/README.md)
- All parameters: [docs/follow/FLAGS.md](docs/follow/FLAGS.md)

Without the car: `BIND_RULE=r0 ENROLL_PHASE=0 python3 -m follow.pipeline --demo` (no camera, models or ROS needed).

**Core principle: losing the person is acceptable; following the wrong person is not.** Someone in similar clothes stepping into the original spot, or cutting in quickly, can still cause the car to follow the wrong person.

---

## 3. Tests

```bash
./scripts/verify.sh                                     # needs pytest; run inside the cloned git directory
FOLLOW_ASSETS=~/follow_pipeline ./scripts/verify.sh     # also runs the ReID tests
```

Some tests need our recordings or compare against older commits; without them they show as skipped, which is expected.

## 4. Project layout

```
app.py, db/, repositories/, templates/, static/   Web backend and frontend (Flask + Socket.IO + SQLite)
main.py, recognition/, config.yaml                 Checkout recognition (YOLO segmentation → tracking → placement check → DINOv2 features → library search → voting)
products/, seed_products.py                        Product reference photos, names and prices
follow/, tools/robot/, docs/follow/                Follow pipeline, car scripts, Raspberry Pi guard, docs
tools/, scripts/                                   Alignment, calibration, environment checks, test entry point
docker-compose.yml, Dockerfile.*, .env.example     Deployment
tests/                                             Unit and flow tests
```

What each recognition parameter does is explained in the comments of `config.yaml` (Chinese).

## 5. License and data sources

Copyright © 2026 0920group

This project uses **layered licensing**:

| Content | License | Commercial use |
|---|---|---|
| Source code, YOLO model weights (`models/pt/`, the follow pipeline's `yolo26n-pose`) | [AGPL-3.0](LICENSE) | Allowed by AGPL, but modified versions (including network services) must publish their source |
| Product reference photos (`products/`, taken by us), documentation, feature head weights, product feature library | [CC BY-NC-SA 4.0](LICENSE-DATA.md) | **No — academic, research and educational use only** |

The code and YOLO weights build on Ultralytics (AGPL-3.0), which does not permit adding a non-commercial restriction, so they stay under AGPL.
The product photos, feature head weights and feature library — what recognition actually depends on — are restricted to non-commercial use. See [LICENSE-DATA.md](LICENSE-DATA.md).

**Models and training data:**

| Item | Source | License / terms |
|---|---|---|
| YOLO product and hand segmentation model | Photos taken and annotated by us, trained with [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) | AGPL-3.0 |
| DINOv2-base backbone | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) | Apache-2.0 |
| Feature head training data | [RPC](https://rpc-dataset.github.io) (194 classes) | Free for academic use; contact the authors for other uses |
| 〃 | [Fruits-360](https://github.com/fruits-360) (80 classes) | CC BY-SA 4.0 (older releases: MIT) |
| 〃 | [AI City Challenge 2022 Track 4](https://www.aicitychallenge.org/) (116 classes) | Organizers' data terms (research use) |
| Human keypoints `yolo26n-pose` | Official Ultralytics weights | AGPL-3.0 |
| ReID `osnet_x0_25` | [deep-person-reid / torchreid](https://github.com/KaiyangZhou/deep-person-reid), pretrained on MSMT17 | Code MIT; MSMT17 research use only |
| pyrealsense2 | [librealsense](https://github.com/IntelRealSense/librealsense) | Apache-2.0 |

The feature head was trained on datasets that are restricted to academic use, which is one reason its weights are non-commercial.

Product packaging, trademarks and brand names belong to their respective owners; the photos are used for recognition research only and imply no license or endorsement from any brand.
Product thumbnails in the web UI (`static/images/`) remain the property of their original owners and are not covered by the licenses above.
