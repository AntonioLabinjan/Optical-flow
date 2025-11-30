"""
How to run:
    python optical_flow_realtime.py

Requirements:
    pip install opencv-python numpy

Keys:
    d - toggle dense (Farneback)
    s - toggle sparse (Shi-Tomasi + Lucas-Kanade)
    v - toggle recording to file (output: output.avi)
    p - pause/unpause
    r - reset sparse tracks
    q or ESC - quit

Notes:
 - For speed, frames are resized to MAX_WIDTH (default 640). You can change it.
 - Dense flow is computed on grayscale and visualised as HSV (hue=angle, value=magnitude) and as sampled arrows.
 - Sparse flow tracks points with motion history visualization.

"""

import cv2
import numpy as np
import time

# ---- User-configurable parameters ----
MAX_WIDTH = 640             # resize width for processing (keeps performance)
FEATURE_PARAMS = dict(maxCorners=500, qualityLevel=0.01, minDistance=7, blockSize=7)
LK_PARAMS = dict(winSize=(15, 15), maxLevel=3,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
FARNEBACK_PARAMS = dict(pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
ARROW_STEP = 16   # how dense arrows are sampled when drawing dense flow

# ---- Initialization ----
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit('Cannot open camera')

ret, frame = cap.read()
if not ret:
    raise SystemExit('Cannot read from camera')

h0, w0 = frame.shape[:2]
resize_scale = 1.0
if w0 > MAX_WIDTH:
    resize_scale = MAX_WIDTH / float(w0)

frame_small = cv2.resize(frame, (int(w0 * resize_scale), int(h0 * resize_scale)))
prev_gray = cv2.cvtColor(frame_small, cv2.COLOR_BGR2GRAY)

# For sparse flow
p0 = cv2.goodFeaturesToTrack(prev_gray, mask=None, **FEATURE_PARAMS)
mask_sparse = np.zeros_like(frame_small)

# For dense flow HSV image
hsv = np.zeros_like(frame_small)
hsv[..., 1] = 255

# Recording
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = None
recording = False

# Toggles
dense_on = True
sparse_on = True
paused = False
show_fps = True

# For FPS calculation
fps = 0.0
t_prev = time.time()

# Color palette for sparse tracks
colors = [tuple(np.random.randint(0, 255, 3).tolist()) for _ in range(1000)]

print("Controls: d=dense, s=sparse, v=record, p=pause, r=reset sparse, q=quit")

while True:
    if not paused:
        ret, frame = cap.read()
        if not ret:
            print('Frame read failed, exiting')
            break

        # Resize for performance
        frame_small = cv2.resize(frame, (int(frame.shape[1] * resize_scale), int(frame.shape[0] * resize_scale)))
        frame_disp = frame_small.copy()
        gray = cv2.cvtColor(frame_small, cv2.COLOR_BGR2GRAY)

        # Calculate time & FPS
        t_now = time.time()
        dt = t_now - t_prev if t_now != t_prev else 1e-6
        fps = 1.0 / dt
        t_prev = t_now

        # ----- Dense Optical Flow (Farneback) -----
        if dense_on:
            flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None,
                                                FARNEBACK_PARAMS['pyr_scale'], FARNEBACK_PARAMS['levels'],
                                                FARNEBACK_PARAMS['winsize'], FARNEBACK_PARAMS['iterations'],
                                                FARNEBACK_PARAMS['poly_n'], FARNEBACK_PARAMS['poly_sigma'], FARNEBACK_PARAMS['flags'])

            # Convert flow to polar coordinates (magnitude and angle)
            mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=True)

            # HSV visualization (hue based on angle, value on normalized magnitude)
            hsv[..., 0] = ang / 2               # OpenCV hue range 0-180
            hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
            dense_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

            # Overlay a semi-transparent dense flow visualization
            overlay = cv2.addWeighted(frame_disp, 0.6, dense_bgr, 0.4, 0)

            # Also draw arrows sampled across the frame
            step = ARROW_STEP
            h, w = gray.shape
            y, x = np.mgrid[step//2:h:step, step//2:w:step].reshape(2, -1).astype(int)
            fx, fy = flow[y, x].T
            # scale arrows for visibility
            scale = 3
            for (xx, yy, dx, dy) in zip(x, y, fx, fy):
                end_point = (int(xx + scale*dx), int(yy + scale*dy))
                cv2.arrowedLine(overlay, (xx, yy), end_point, (0, 255, 0), 1, tipLength=0.3)

            frame_disp = overlay

        # ----- Sparse Optical Flow (Lucas-Kanade) -----
        if sparse_on:
            if p0 is None or len(p0) == 0:
                # re-detect features if none found
                p0 = cv2.goodFeaturesToTrack(prev_gray, mask=None, **FEATURE_PARAMS)
                mask_sparse = np.zeros_like(frame_small)

            if p0 is not None and len(p0) > 0:
                p1, st, err = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, **LK_PARAMS)
                if p1 is None:
                    p0 = None
                else:
                    good_new = p1[st == 1]
                    good_old = p0[st == 1]

                    # Draw the tracks
                    for i, (new, old) in enumerate(zip(good_new, good_old)):
                        a, b = new.ravel()
                        c, d = old.ravel()
                        color = colors[i % len(colors)]
                        cv2.line(mask_sparse, (int(a), int(b)), (int(c), int(d)), color, 2)
                        cv2.circle(frame_disp, (int(a), int(b)), 3, color, -1)

                    frame_disp = cv2.add(frame_disp, mask_sparse)

                    # Prepare for next iteration
                    p0 = good_new.reshape(-1, 1, 2)

        # Show FPS and toggles
        info_text = f"FPS: {fps:.1f} | Dense: {'ON' if dense_on else 'OFF'} | Sparse: {'ON' if sparse_on else 'OFF'} | Rec: {'ON' if recording else 'OFF'}"
        cv2.putText(frame_disp, info_text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Display
        cv2.imshow('Optical Flow (dense + sparse)', frame_disp)

        # Recording
        if recording:
            if out is None:
                H, W = frame_disp.shape[:2]
                out = cv2.VideoWriter('output.avi', fourcc, 20.0, (W, H))
            out.write(frame_disp)

        # Prepare for next loop
        prev_gray = gray.copy()

    # ----- Key handling -----
    key = cv2.waitKey(1) & 0xFF
    if key != 255:
        # react to keys even while paused
        if key == ord('q') or key == 27:
            break
        elif key == ord('d'):
            dense_on = not dense_on
            print('Dense toggled', dense_on)
        elif key == ord('s'):
            sparse_on = not sparse_on
            print('Sparse toggled', sparse_on)
        elif key == ord('p'):
            paused = not paused
            print('Paused' if paused else 'Resumed')
        elif key == ord('r'):
            # reset tracks
            p0 = cv2.goodFeaturesToTrack(prev_gray, mask=None, **FEATURE_PARAMS)
            mask_sparse = np.zeros_like(frame_small)
            print('Sparse tracks reset')
        elif key == ord('v'):
            recording = not recording
            if not recording and out is not None:
                out.release()
                out = None
                print('Stopped recording (output.avi saved)')
            else:
                print('Started recording')

# Cleanup
cap.release()
if out is not None:
    out.release()
cv2.destroyAllWindows()
print('Exited')
