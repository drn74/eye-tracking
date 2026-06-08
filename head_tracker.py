"""
head_tracker.py
---------------
Head Pose Estimation using MediaPipe PoseLandmarker (BlazePose, Tasks API)
+ cv2.solvePnP.

Replaced FaceLandmarker with PoseLandmarker on 2026-05-31 to extend the
reliable tracking range from ~1.5 m (face-only) to 4–5 m.  BlazePose
provides nose, ear, and shoulder landmarks that are macroscopic enough to
survive at room-scale distances.

Architecture decision: solvePnP is run every POSE_INTERVAL frames; between
solves the last valid (rvec, tvec) is reused so the display loop stays fluid
and OpenCV never blocks on inference.

Coordinate system (standard OpenCV/camera convention):
  - X: right
  - Y: down
  - Z: away from camera, into the scene (positive depth)

World model points are in millimetres, centred at the nose tip (ID 0 = origin).

MediaPipe API note: this file uses the Tasks API (mediapipe.tasks.python.vision),
not the deprecated mp.solutions.face_mesh which was removed in MediaPipe >= 0.10.
Requires: pose_landmarker.task model file in the same directory as this script.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.core.base_options import BaseOptions

# ---------------------------------------------------------------------------
# Configuration — all magic numbers live here, never inline
# ---------------------------------------------------------------------------

POSE_INTERVAL: int = 1           # Run solvePnP every N frames
CAMERA_INDEX: int = 0            # Default webcam
WINDOW_TITLE: str = "Head Tracker (Pose) — Press Q to quit"

# Path to the MediaPipe Pose Landmarker model asset (Tasks API).
# Download from:
#   https://storage.googleapis.com/mediapipe-models/pose_landmarker/
#   pose_landmarker_full/float16/latest/pose_landmarker_full.task
POSE_LANDMARKER_MODEL: str = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "pose_landmarker.task"
)

# MediaPipe Pose Landmarker parameters
MP_MAX_POSES: int = 1
MP_DETECT_CONF: float = 0.3
MP_PRESENCE_CONF: float = 0.3
MP_TRACK_CONF: float = 0.3

# EMA smoothing factor for pose angles and distance.
# 0.0 = frozen (no update), 1.0 = no smoothing (raw value).
POSE_EMA_ALPHA: float = 0.25

# Minimum per-landmark visibility score to accept a PnP solve.
# BlazePose always returns 33 landmarks even when some are occluded or
# out-of-frame; those landmarks get low visibility scores and unreliable
# coordinates that would silently corrupt solvePnP.  Landmarks below this
# threshold cause extract_image_points to return None so the solve is skipped.
LANDMARK_VISIBILITY_THRESHOLD: float = 0.5

# BlazePose landmark IDs for the 7 stable, macroscopic points used in the
# PnP solve.  These are well-separated in 3D space and remain visible at
# distances up to 4–5 m, unlike face-only landmarks.
#
# Reference (MediaPipe BlazePose topology):
#   https://developers.google.com/mediapipe/solutions/vision/pose_landmarker
LANDMARK_IDS: list[int] = [
    0,   # Nose tip       — origin of the 3-D model
    7,   # Left ear
    8,   # Right ear
    9,   # Mouth left corner
    10,  # Mouth right corner
    11,  # Left shoulder
    12,  # Right shoulder
]

# 3-D world model in millimetres, SAME ORDER as LANDMARK_IDS.
# Values derived from averaged adult anthropometry.
#
# Sign conventions — IMPORTANT: cv2.flip(frame, 1) is applied BEFORE MediaPipe,
# so MediaPipe sees a horizontally-mirrored image. In the flipped frame:
#   - Subject-left  ear/mouth (ID  7,  9) appears on the LEFT  → X negative
#   - Subject-right ear/mouth (ID  8, 10) appears on the RIGHT → X positive
# Y+ points downward; shoulders (below nose) have Y positive. Z- means behind nose.
#
# Anthropometric reference values (adult average):
#   Inter-auricular span: ~155 mm → ±77.5 mm in X
#   Mouth width: ~50 mm → ±25 mm in X; ~20 mm below nose; ~15 mm behind nose
#   Nose-to-shoulder height: ~170 mm in Y
#   Shoulder width: ~280 mm → ±140 mm in X
#   Ear depth behind nose: ~60 mm in Z
#   Shoulder depth behind nose: ~90 mm in Z
WORLD_POINTS_MM: np.ndarray = np.array(
    [
        [   0.0,    0.0,   0.0],  # ID  0 — Nose tip (origin)
        [ -77.5,   -5.0, -60.0],  # ID  7 — Left ear
        [  77.5,   -5.0, -60.0],  # ID  8 — Right ear
        [ -25.0,   20.0, -15.0],  # ID  9 — Mouth left corner
        [  25.0,   20.0, -15.0],  # ID 10 — Mouth right corner
        [-140.0,  170.0, -90.0],  # ID 11 — Left shoulder
        [ 140.0,  170.0, -90.0],  # ID 12 — Right shoulder
    ],
    dtype=np.float64,
)

# Distance clamping to reject physically implausible estimates (cm)
DISTANCE_MIN_CM: float = 15.0
DISTANCE_MAX_CM: float = 500.0   # Extended from 300 to 500 cm to cover 4–5 m range

# Overlay appearance
LANDMARK_COLOUR: tuple[int, int, int] = (0, 255, 0)   # Green
LANDMARK_RADIUS: int = 4
TEXT_COLOUR: tuple[int, int, int] = (0, 255, 255)     # Cyan
TEXT_FONT = cv2.FONT_HERSHEY_SIMPLEX
TEXT_SCALE: float = 0.65
TEXT_THICKNESS: int = 2

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
log = logging.getLogger("head_tracker")

# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class HeadPose:
    """Holds the latest solved head pose.

    Attributes
    ----------
    pitch_deg:
        Rotation around the X-axis (positive = looking down).
    yaw_deg:
        Rotation around the Y-axis (positive = looking right).
    distance_cm:
        Estimated straight-line camera-to-nose distance in centimetres
        (Euclidean norm of tvec, not the Z component alone).
    valid:
        False until the first successful solvePnP call, or after tracking loss.
    """

    pitch_deg: float = 0.0
    yaw_deg: float = 0.0
    distance_cm: float = 0.0
    valid: bool = False


def invalidate_pose(pose: HeadPose) -> HeadPose:
    """Return a copy of *pose* marked invalid, preserving the last values.

    Used by every failure path in the main loop (no detection, low-visibility
    landmarks, a failed solvePnP, or an inference exception) so the HUD shows
    "--" instead of replaying a stale reading as if it were live.  The numeric
    fields are carried over only so a downstream consumer can still inspect the
    last-known values; ``valid=False`` is the authoritative signal.
    """
    return HeadPose(
        pitch_deg=pose.pitch_deg,
        yaw_deg=pose.yaw_deg,
        distance_cm=pose.distance_cm,
        valid=False,
    )


# ---------------------------------------------------------------------------
# Camera matrix helpers
# ---------------------------------------------------------------------------


def build_camera_matrix(frame_width: int, frame_height: int) -> np.ndarray:
    """Return a 3x3 pinhole camera matrix from frame dimensions.

    The focal length is approximated as ``frame_width`` (pixels), which is a
    standard first-pass heuristic when real intrinsics are unknown.  It is
    equivalent to assuming a 53.1° horizontal FOV — close to a typical webcam.

    Math: for a pinhole camera, f_x ≈ W / (2 * tan(FoV_h / 2)).  Setting
    f_x = W corresponds to FoV_h ≈ 53.1°.  The principal point is placed at
    the image centre (cx = W/2, cy = H/2).

    Parameters
    ----------
    frame_width, frame_height:
        Resolution of the captured frame in pixels.

    Returns
    -------
    np.ndarray
        Shape (3, 3), dtype float64.
    """
    f = float(frame_width)          # focal length in pixels
    cx = frame_width  / 2.0
    cy = frame_height / 2.0
    return np.array(
        [[f,  0.0, cx],
         [0.0, f,  cy],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


# ---------------------------------------------------------------------------
# Rotation vector → Euler angles
# ---------------------------------------------------------------------------


def rvec_to_euler_deg(rvec: np.ndarray) -> tuple[float, float, float]:
    """Convert a Rodrigues rotation vector to Euler angles (degrees).

    Uses cv2.Rodrigues to get the 3×3 rotation matrix R, then decomposes it
    with a ZYX (yaw-pitch-roll) convention.

    Convention (OpenCV camera frame: X right, Y down, Z into the scene):
      - Pitch: rotation about X — positive = nose tilts down (nodding).
      - Yaw:   rotation about Y — positive = face turns right.
      - Roll:  rotation about Z — positive = head tilts to the right shoulder.

    The standard ZYX decomposition below extracts the rotations about X, Y and
    Z respectively, in that order.  These map directly to pitch/yaw/roll in the
    camera convention above, so they are assigned accordingly.  (A previous
    version of this file mislabeled the three angles, which made the reported
    "pitch" actually track horizontal head turn and dropped the true nod.)

    No sign flip is applied: the returned values follow the raw OpenCV
    convention.  Adjust here if a downstream consumer expects different signs.

    Parameters
    ----------
    rvec:
        Shape (3, 1) or (3,), Rodrigues rotation vector from solvePnP.

    Returns
    -------
    (pitch_deg, yaw_deg, roll_deg) as floats.
    """
    R, _ = cv2.Rodrigues(rvec)

    # ZYX decomposition (same as many IMU/aviation references).
    # sy = sqrt(R[0,0]^2 + R[1,0]^2) — detects gimbal lock.
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        pitch = np.arctan2( R[2, 1], R[2, 2])  # rotation about X
        yaw   = np.arctan2(-R[2, 0], sy)        # rotation about Y
        roll  = np.arctan2( R[1, 0], R[0, 0])  # rotation about Z
    else:
        # Gimbal lock — roll is undefined; freeze it at zero.
        pitch = np.arctan2(-R[1, 2], R[1, 1])
        yaw   = np.arctan2(-R[2, 0], sy)
        roll  = 0.0

    return (
        float(np.degrees(pitch)),
        float(np.degrees(yaw)),
        float(np.degrees(roll)),
    )


# ---------------------------------------------------------------------------
# Landmark extraction
# ---------------------------------------------------------------------------


def extract_image_points(
    pose_landmarks: list,
    landmark_ids: list[int],
    frame_width: int,
    frame_height: int,
) -> Optional[np.ndarray]:
    """Extract pixel coordinates for the given landmark IDs.

    MediaPipe Tasks API returns normalised coordinates in [0, 1] per landmark;
    we de-normalise them to pixel space here so that solvePnP receives
    consistent units.

    BlazePose always emits all 33 landmarks even when some are occluded or
    outside the frame.  Those landmarks receive low ``visibility`` scores and
    spatially unreliable coordinates that would silently corrupt solvePnP.
    This function returns ``None`` if any required landmark falls below
    ``LANDMARK_VISIBILITY_THRESHOLD``, causing the caller to skip the solve.

    Parameters
    ----------
    pose_landmarks:
        A flat list of NormalizedLandmark objects for a single detected pose,
        as returned by ``PoseLandmarkerResult.pose_landmarks[i]``.
    landmark_ids:
        Ordered list of MediaPipe BlazePose landmark indices.
    frame_width, frame_height:
        Frame resolution for de-normalisation.

    Returns
    -------
    np.ndarray
        Shape (N, 1, 2), dtype float64 — the format expected by solvePnP.
    None
        If any landmark has ``visibility < LANDMARK_VISIBILITY_THRESHOLD``.
    """
    pts = []
    for lm_id in landmark_ids:
        lm = pose_landmarks[lm_id]
        if lm.visibility < LANDMARK_VISIBILITY_THRESHOLD:
            return None
        x_px = lm.x * frame_width
        y_px = lm.y * frame_height
        pts.append([x_px, y_px])
    return np.array(pts, dtype=np.float64).reshape(-1, 1, 2)


# ---------------------------------------------------------------------------
# Head pose solver
# ---------------------------------------------------------------------------


def solve_head_pose(
    image_points: np.ndarray,
    world_points: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    prev_rvec: Optional[np.ndarray],
    prev_tvec: Optional[np.ndarray],
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[HeadPose]]:
    """Run solvePnP and return the rotation/translation vectors + decoded pose.

    Uses SOLVEPNP_ITERATIVE.  When a previous solution is available it is
    supplied as an initial guess (``useExtrinsicGuess=True``) to improve
    frame-to-frame stability and convergence speed.

    Why ITERATIVE over EPNP?
    ITERATIVE (Levenberg-Marquardt) refines an initial guess to sub-pixel
    reprojection error.  EPNP is faster for a cold start but does not accept
    an initial guess.  Given we run every POSE_INTERVAL frames, the extra
    ~0.3 ms per solve is negligible, and stability matters more.

    Distance is computed as the Euclidean norm of the translation vector
    (||tvec||), not just the Z component.  This gives true camera-to-origin
    distance regardless of head orientation, and is more robust when the body
    is off-axis (lateral or vertical displacement from the camera centre).

    Parameters
    ----------
    image_points:
        Shape (N, 1, 2) pixel coordinates.
    world_points:
        Shape (N, 3) world coordinates in mm.
    camera_matrix:
        3×3 float64 intrinsic matrix.
    dist_coeffs:
        Distortion coefficients (4×1 zeros for undistorted capture).
    prev_rvec, prev_tvec:
        Previous solution for warm-start; pass None on the first frame.

    Returns
    -------
    (rvec, tvec, HeadPose) on success; (None, None, None) on failure.
    """
    use_guess = prev_rvec is not None and prev_tvec is not None

    success, rvec, tvec = cv2.solvePnP(
        world_points,
        image_points,
        camera_matrix,
        dist_coeffs,
        rvec=prev_rvec.copy() if use_guess else None,
        tvec=prev_tvec.copy() if use_guess else None,
        useExtrinsicGuess=use_guess,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )

    if not success:
        log.warning("solvePnP failed — skipping this frame")
        return None, None, None

    pitch, yaw, _ = rvec_to_euler_deg(rvec)

    # Use the full Euclidean norm of tvec for true camera-to-body distance.
    # This avoids underestimating distance when the subject is off-axis, unlike
    # reading tvec[2] (Z only) which assumes the subject is centred on the
    # optical axis.  Convert mm → cm by dividing by 10.
    raw_z_cm = float(np.linalg.norm(tvec)) / 10.0
    distance_cm = float(np.clip(raw_z_cm, DISTANCE_MIN_CM, DISTANCE_MAX_CM))

    pose = HeadPose(
        pitch_deg=pitch,
        yaw_deg=yaw,
        distance_cm=distance_cm,
        valid=True,
    )
    return rvec, tvec, pose


# ---------------------------------------------------------------------------
# World-space gaze computation
# ---------------------------------------------------------------------------


def compute_gaze_vector(
    tvec: np.ndarray,
    tilt_deg: float,
    height_cm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert solvePnP tvec to world coords and compute gaze vector.

    solvePnP returns ``tvec`` in camera space (mm).  We:

    1. Apply a rotation around X by ``tilt_deg`` to correct for camera
       downward tilt.  If the camera tilts down, user points are lifted
       in world Y by the same angle.
    2. Convert mm → cm.
    3. Subtract the avatar origin (monitor centre = [0, height_cm, 0]
       below the camera along world Y).
    4. Return the user world position (cm) and the normalised gaze vector.

    Coordinate convention (Y+ = down in camera space, preserved in world
    space after the tilt correction):
      - X: right
      - Y: down
      - Z: away from camera (depth)

    Parameters
    ----------
    tvec:
        Shape (3, 1) or (3,) — translation vector from solvePnP (mm).
    tilt_deg:
        Camera downward tilt angle in degrees (from the trackbar).
    height_cm:
        Camera height above the monitor centre in cm (from the trackbar).

    Returns
    -------
    (world_cm, gaze_dir)
        world_cm: user position in world cm.
        gaze_dir: normalised 3-D unit vector from monitor centre to user.
    """
    tilt_rad = np.radians(tilt_deg)
    ct, st = np.cos(tilt_rad), np.sin(tilt_rad)
    # Rotation matrix around X axis — corrects camera downward tilt so that
    # a point directly in front of the tilted camera maps back to the world
    # horizontal plane.
    R_tilt = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0,  ct, -st],
            [0.0,  st,  ct],
        ],
        dtype=np.float64,
    )
    # tvec may arrive as (3, 1) — flatten to (3,) before matrix multiply.
    t = tvec.flatten()
    world_mm = R_tilt @ t
    world_cm = world_mm / 10.0  # mm → cm

    # Monitor centre is height_cm below the camera along world Y (Y+ = down).
    avatar_pos = np.array([0.0, height_cm, 0.0], dtype=np.float64)
    gaze_vec = world_cm - avatar_pos  # vector from monitor centre to user

    norm = np.linalg.norm(gaze_vec)
    if norm < 1e-6:
        return world_cm, np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return world_cm, (gaze_vec / norm).astype(np.float64)


# ---------------------------------------------------------------------------
# Avatar canvas drawing
# ---------------------------------------------------------------------------


def draw_avatar(
    canvas: np.ndarray,
    gaze_dir: Optional[np.ndarray],
) -> None:
    """Draw schematic avatar eyes and a nose-vector on a black canvas.

    The avatar represents the monitor-facing side of the user's head as
    seen from the camera.  Pupil offset is driven by the 3-D gaze direction
    so the eyes visually track the user's lateral and vertical position.

    Gaze direction convention:
      - x positive → user is to the right → pupil shifts right
      - y positive → user is below monitor → pupil shifts down
        (Y+ = down in image space, matching OpenCV convention)
      - z always positive (user is in front of the monitor)

    Parameters
    ----------
    canvas:
        BGR image array to draw on (modified in place), shape (H, W, 3).
    gaze_dir:
        Normalised 3-D unit vector [x, y, z] from monitor to user, or None
        when tracking is lost (draws a neutral forward-facing avatar).
    """
    h, w = canvas.shape[:2]
    cx, cy = w // 2, h // 2

    # Eye geometry constants (pixels)
    eye_sep    = 70   # half-distance between the two eye centres
    eye_rx     = 36   # sclera ellipse horizontal radius
    eye_ry     = 28   # sclera ellipse vertical radius
    iris_r     = 18   # iris circle radius
    pupil_r    = 9    # pupil circle radius
    max_offset = 10   # max pupil displacement from iris centre

    left_eye  = (cx - eye_sep, cy)
    right_eye = (cx + eye_sep, cy)

    # Compute pixel offset for iris/pupil from gaze direction.
    # arctan2 azimuth/elevation are computed for the HUD label; the raw
    # component magnitudes drive the pixel offset because they are already
    # bounded to [-1, 1] by the unit-vector constraint.
    if gaze_dir is not None:
        # Negate X only: cv2.flip(frame,1) mirrors the frame *horizontally*
        # before MediaPipe, so tvec[0] is negative when the user is physically
        # to the right; negating restores the intuitive lateral direction.
        # Y is NOT mirrored (the flip is horizontal), so it is used as-is:
        # gaze_dir[1] > 0 means the user is below the monitor (Y+ = down), which
        # shifts the pupil down — matching the convention documented above.
        px = int(np.clip(-gaze_dir[0] * max_offset, -max_offset, max_offset))
        py = int(np.clip(gaze_dir[1] * max_offset, -max_offset, max_offset))
    else:
        px, py = 0, 0

    for ex, ey in [left_eye, right_eye]:
        # Sclera (white)
        cv2.ellipse(canvas, (ex, ey), (eye_rx, eye_ry), 0, 0, 360, (220, 220, 220), -1)
        # Clamp iris centre so it never exits the sclera boundary.
        iris_cx = int(np.clip(ex + px, ex - (eye_rx - iris_r), ex + (eye_rx - iris_r)))
        iris_cy = int(np.clip(ey + py, ey - (eye_ry - iris_r), ey + (eye_ry - iris_r)))
        # Iris (brown-grey)
        cv2.circle(canvas, (iris_cx, iris_cy), iris_r, (120, 80, 40), -1)
        # Pupil (black)
        cv2.circle(canvas, (iris_cx, iris_cy), pupil_r, (0, 0, 0), -1)
        # Eye outline
        cv2.ellipse(canvas, (ex, ey), (eye_rx, eye_ry), 0, 0, 360, (180, 180, 180), 2)

    # Nose vector: arrow from midpoint between eyes pointing toward the
    # lateral/vertical projection of the gaze direction.
    nose_start = (cx, cy + eye_ry + 6)
    if gaze_dir is not None:
        arrow_len = 55
        nx = int(cx - gaze_dir[0] * arrow_len)  # negate X (horizontal mirror flip)
        ny = int(cy + eye_ry + 6 + gaze_dir[1] * arrow_len)  # Y as-is (no vertical mirror)
        cv2.arrowedLine(canvas, nose_start, (nx, ny), (80, 200, 80), 2, tipLength=0.3)

        # HUD label: azimuth and elevation in degrees
        az_deg = int(np.degrees(np.arctan2(gaze_dir[0], gaze_dir[2])))
        el_deg = int(np.degrees(np.arctan2(
            -gaze_dir[1],
            np.sqrt(gaze_dir[0] ** 2 + gaze_dir[2] ** 2),
        )))
        label = f"az:{az_deg:+d} el:{el_deg:+d}"
    else:
        # No tracking: short stub pointing straight ahead
        cv2.arrowedLine(
            canvas, nose_start, (cx, cy + eye_ry + 40), (60, 60, 60), 2, tipLength=0.3
        )
        label = "AVATAR"

    cv2.putText(
        canvas, label,
        (10, h - 14),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1, cv2.LINE_AA,
    )


# ---------------------------------------------------------------------------
# Overlay drawing
# ---------------------------------------------------------------------------


def draw_overlay(
    frame: np.ndarray,
    image_points: Optional[np.ndarray],
    pose: HeadPose,
) -> None:
    """Draw landmark dots and pose text onto *frame* in-place.

    Parameters
    ----------
    frame:
        BGR image array — modified in place.
    image_points:
        Shape (N, 1, 2) pixel coordinates, or None if no pose detected.
    pose:
        Current HeadPose; drawn even when stale (valid=False shows dashes).
    """
    if image_points is not None:
        for pt in image_points.reshape(-1, 2):
            cv2.circle(frame, (int(pt[0]), int(pt[1])), LANDMARK_RADIUS, LANDMARK_COLOUR, -1)

    if pose.valid:
        lines = [
            f"Pitch: {pose.pitch_deg:+.1f} deg",
            f"Yaw:   {pose.yaw_deg:+.1f} deg",
            f"Dist:  {pose.distance_cm:.1f} cm",
        ]
    else:
        lines = ["Pitch: --", "Yaw:   --", "Dist:  --"]

    y0 = 32
    line_h = 28
    for i, text in enumerate(lines):
        # Drop-shadow for readability over any background
        cv2.putText(
            frame, text, (11, y0 + i * line_h),
            TEXT_FONT, TEXT_SCALE, (0, 0, 0), TEXT_THICKNESS + 1, cv2.LINE_AA,
        )
        cv2.putText(
            frame, text, (10, y0 + i * line_h),
            TEXT_FONT, TEXT_SCALE, TEXT_COLOUR, TEXT_THICKNESS, cv2.LINE_AA,
        )


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def run() -> None:
    """Main capture-and-display loop.

    Design notes:
    - All MediaPipe + solvePnP work happens synchronously in this single loop.
      A second thread is *not* needed here because solvePnP runs only every
      POSE_INTERVAL frames; the remaining frames are pure OpenCV display at
      full webcam FPS, which is inherently lightweight.
    - Frame counter resets modulo POSE_INTERVAL to avoid integer overflow on
      long runs.
    - All exceptions inside the loop are caught to prevent crashes on transient
      errors (e.g., a single corrupt frame from the webcam driver).
    - EMA (Exponential Moving Average) is applied to pitch, yaw, and distance
      to reduce per-frame jitter from solvePnP.  Alpha=POSE_EMA_ALPHA controls
      the smoothing: lower values are smoother but lag more on fast movement.
    """
    # ---------------------------------------------------------------------- #
    #  Pre-flight: verify the model file exists before doing anything else   #
    # ---------------------------------------------------------------------- #
    if not os.path.isfile(POSE_LANDMARKER_MODEL):
        log.error(
            "MediaPipe model not found at: %s\n"
            "Download it from:\n"
            "  https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_full/float16/latest/pose_landmarker_full.task\n"
            "and place it in the same directory as head_tracker.py.",
            POSE_LANDMARKER_MODEL,
        )
        sys.exit(1)

    # ---------------------------------------------------------------------- #
    #  Camera init                                                            #
    # ---------------------------------------------------------------------- #
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        log.error("Cannot open camera index %d — aborting.", CAMERA_INDEX)
        sys.exit(1)

    # Read one frame to learn the resolution before building the camera matrix.
    ret, probe = cap.read()
    if not ret or probe is None:
        log.error("Cannot read from camera — aborting.")
        cap.release()
        sys.exit(1)

    h, w = probe.shape[:2]
    log.info("Camera opened: %d x %d", w, h)

    camera_matrix = build_camera_matrix(w, h)
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    # ---------------------------------------------------------------------- #
    #  OpenCV window + trackbars — must be created before the loop so that   #
    #  cv2.imshow and cv2.getTrackbarPos always find the named window.        #
    #                                                                         #
    #  "Tilt x0.1 deg"  range 0–450  → 0.0°–45.0° in 0.1° steps            #
    #  "Height cm"       range 0–100  → 0–100 cm, default 50 cm              #
    # ---------------------------------------------------------------------- #
    cv2.namedWindow(WINDOW_TITLE)
    cv2.createTrackbar("Tilt x0.1 deg", WINDOW_TITLE, 0,  450, lambda _: None)
    cv2.createTrackbar("Height cm",     WINDOW_TITLE, 50, 100, lambda _: None)

    # ---------------------------------------------------------------------- #
    #  MediaPipe Pose Landmarker — Tasks API                                  #
    #                                                                         #
    #  RunningMode.VIDEO is required when calling detect_for_video() with     #
    #  monotonically increasing timestamps.  It enables temporal tracking     #
    #  across frames (equivalent to static_image_mode=False in the old API).  #
    # ---------------------------------------------------------------------- #
    options = mp_vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=POSE_LANDMARKER_MODEL),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=MP_MAX_POSES,
        min_pose_detection_confidence=MP_DETECT_CONF,
        min_pose_presence_confidence=MP_PRESENCE_CONF,
        min_tracking_confidence=MP_TRACK_CONF,
        output_segmentation_masks=False,
    )
    pose_landmarker = mp_vision.PoseLandmarker.create_from_options(options)

    # ---------------------------------------------------------------------- #
    #  Persistent state between solvePnP solves                              #
    # ---------------------------------------------------------------------- #
    last_pose   = HeadPose()
    last_rvec: Optional[np.ndarray] = None
    last_tvec: Optional[np.ndarray] = None
    last_image_points: Optional[np.ndarray] = None

    # EMA state — initialised to zero; first valid pose seeds them.
    # `smoother_seeded` tracks whether the EMA has ever been bootstrapped; it
    # stays True across brief tracking dropouts so a single dropped frame does
    # not reset the accumulated smoothing (unlike keying off last_pose.valid).
    smoothed_pitch: float = 0.0
    smoothed_yaw:   float = 0.0
    smoothed_dist:  float = 0.0
    smoother_seeded: bool = False

    frame_count: int = 0
    _mp_timestamp: int = 0
    fps_timer = time.perf_counter()
    fps_display: float = 0.0
    fps_frames: int = 0

    # Gaze vector state — updated each frame when tracking is active.
    gaze_dir:      Optional[np.ndarray] = None
    avatar_canvas = np.zeros((h, w, 3), dtype=np.uint8)
    # Preallocated side-by-side display buffer [video | avatar] to avoid a
    # fresh (h, 2w, 3) allocation from np.hstack on every frame.
    display = np.zeros((h, w * 2, 3), dtype=np.uint8)

    log.info("Starting head tracker. Press Q in the window to quit.")

    while True:
        # Read trackbar values every frame (cheap integer reads, no blocking).
        tilt_deg  = cv2.getTrackbarPos("Tilt x0.1 deg", WINDOW_TITLE) / 10.0
        height_cm = float(cv2.getTrackbarPos("Height cm", WINDOW_TITLE))

        ret, frame = cap.read()
        if not ret or frame is None:
            log.warning("Frame grab failed — skipping.")
            time.sleep(0.01)   # Avoid busy-loop hammering the driver on repeated failure
            continue

        frame = cv2.flip(frame, 1)

        # ------------------------------------------------------------------ #
        #  Every POSE_INTERVAL frames: run MediaPipe + solvePnP              #
        # ------------------------------------------------------------------ #
        if frame_count % POSE_INTERVAL == 0:
            # Set True only on a fully successful detect → solve → decode.
            # Every other path (no detection, low-visibility landmarks, a
            # failed solvePnP, or an inference exception) leaves this False and
            # converges on the single invalidation block after the try/except.
            pose_updated = False
            try:
                # MediaPipe Tasks API requires an mp.Image wrapper around the
                # RGB numpy array.  cvtColor allocates its own buffer, so this
                # is not an extra copy of the original BGR frame.
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Timestamp must be strictly monotonically increasing in VIDEO
                # mode.  A simple incrementing counter guarantees this even when
                # two frames arrive within the same millisecond (which
                # perf_counter*1000 truncated to int cannot guarantee at 60+ FPS).
                _mp_timestamp += 1
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                results = pose_landmarker.detect_for_video(mp_image, _mp_timestamp)

                # results.pose_landmarks is a list of lists; each inner list
                # contains NormalizedLandmark objects indexed by landmark ID.
                # extract_image_points returns None when a required landmark is
                # below the visibility threshold (coordinates unreliable).
                pose_lm = results.pose_landmarks[0] if results.pose_landmarks else None
                image_pts = (
                    extract_image_points(pose_lm, LANDMARK_IDS, w, h)
                    if pose_lm is not None
                    else None
                )

                if image_pts is not None:
                    rvec, tvec, pose = solve_head_pose(
                        image_pts,
                        WORLD_POINTS_MM,
                        camera_matrix,
                        dist_coeffs,
                        last_rvec,
                        last_tvec,
                    )

                    if pose is not None:
                        # Apply EMA smoothing to reduce solvePnP jitter.  The
                        # smoother is seeded once with the first valid reading
                        # (to avoid a slow ramp-up from zero) and then kept
                        # running across brief dropouts, so a single dropped
                        # frame no longer discards the accumulated smoothing.
                        if smoother_seeded:
                            smoothed_pitch = (
                                POSE_EMA_ALPHA * pose.pitch_deg
                                + (1 - POSE_EMA_ALPHA) * smoothed_pitch
                            )
                            smoothed_yaw = (
                                POSE_EMA_ALPHA * pose.yaw_deg
                                + (1 - POSE_EMA_ALPHA) * smoothed_yaw
                            )
                            smoothed_dist = (
                                POSE_EMA_ALPHA * pose.distance_cm
                                + (1 - POSE_EMA_ALPHA) * smoothed_dist
                            )
                        else:
                            smoothed_pitch = pose.pitch_deg
                            smoothed_yaw   = pose.yaw_deg
                            smoothed_dist  = pose.distance_cm
                            smoother_seeded = True

                        last_pose = HeadPose(
                            pitch_deg=smoothed_pitch,
                            yaw_deg=smoothed_yaw,
                            distance_cm=smoothed_dist,
                            valid=True,
                        )
                        last_rvec         = rvec
                        last_tvec         = tvec
                        last_image_points = image_pts

                        # Compute world-space gaze direction using current
                        # trackbar tilt and height values. The world
                        # position is not needed downstream, so discard it.
                        _, gaze_dir = compute_gaze_vector(
                            last_tvec, tilt_deg, height_cm
                        )

                        log.debug(
                            "Pitch: %+.1f° | Yaw: %+.1f° | Dist: %.1f cm | "
                            "Gaze: (%+.3f, %+.3f, %+.3f)",
                            smoothed_pitch, smoothed_yaw, smoothed_dist,
                            gaze_dir[0], gaze_dir[1], gaze_dir[2],
                        )
                        pose_updated = True

            except Exception as exc:  # noqa: BLE001
                log.warning("Inference error on frame %d: %s", frame_count, exc)

            if not pose_updated:
                # Single convergence point for every failure path. Clear the
                # landmark overlay and gaze, and mark the pose invalid so the
                # HUD shows "--" rather than silently replaying a stale but
                # "valid" reading.
                last_image_points = None
                gaze_dir          = None
                last_pose = invalidate_pose(last_pose)

        # ------------------------------------------------------------------ #
        #  Every frame: draw overlay with latest (possibly stale) result     #
        # ------------------------------------------------------------------ #
        draw_overlay(frame, last_image_points, last_pose)

        # Lightweight FPS counter in top-right corner
        fps_frames += 1
        now = time.perf_counter()
        elapsed = now - fps_timer
        if elapsed >= 1.0:
            fps_display = fps_frames / elapsed
            fps_frames = 0
            fps_timer = now

        fps_text = f"FPS: {fps_display:.0f}"
        cv2.putText(frame, fps_text, (w - 110, 28), TEXT_FONT, TEXT_SCALE, (0, 0, 0), TEXT_THICKNESS + 1, cv2.LINE_AA)
        cv2.putText(frame, fps_text, (w - 111, 27), TEXT_FONT, TEXT_SCALE, (200, 200, 200), TEXT_THICKNESS, cv2.LINE_AA)

        # Build avatar canvas (black, same size as the video frame) and
        # compose into the preallocated double-width buffer: [video | avatar].
        avatar_canvas[:] = 0
        draw_avatar(avatar_canvas, gaze_dir)
        display[:, :w] = frame
        display[:, w:] = avatar_canvas

        cv2.imshow(WINDOW_TITLE, display)

        # Increment and wrap to avoid overflow on very long sessions
        frame_count = (frame_count + 1) % (POSE_INTERVAL * 1_000_000)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            log.info("Q pressed — shutting down.")
            break

    pose_landmarker.close()
    cap.release()
    cv2.destroyAllWindows()
    log.info("Head tracker stopped cleanly.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run()
