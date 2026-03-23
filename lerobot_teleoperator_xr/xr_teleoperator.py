"""
LeRobot Teleoperator plugin for XR (VR) teleoperation.

Reads VR controller tracking data via TeleVuerWrapper and converts it to
xArm Cartesian actions (6 Cartesian + 1 gripper).  A read-only XArmAPI
connection is used to capture the robot's pose at activation time and an
ImageClient streams camera images to the headset.
"""

import logging
from functools import cached_property
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from lerobot.teleoperators.teleoperator import Teleoperator

from .config_xr_teleoperator import XRTeleoperatorConfig

logger = logging.getLogger(__name__)

# Feature name constants (must match the robot's action space)
CART_NAMES = ["cart_x", "cart_y", "cart_z", "cart_roll", "cart_pitch", "cart_yaw"]
GRIPPER_NAME = "gripper"


class XRTeleoperator(Teleoperator):
    """
    LeRobot-compatible XR teleoperator.

    Produces 7-float actions: 6 Cartesian pose values + 1 gripper position.
    """

    config_class = XRTeleoperatorConfig
    name = "xr_teleoperator"

    def __init__(self, config: XRTeleoperatorConfig):
        super().__init__(config)
        self.config = config

        self._arm = None            # read-only XArmAPI
        self._tv_wrapper = None     # TeleVuerWrapper
        self._img_client = None     # ImageClient
        self._connected = False

        # --- Internal state machine (ported from teleop_tele_xarm.py) ---
        self._teleop_active = False
        self._vr_origin = None          # (4,4) VR wrist SE(3) at activation
        self._head_origin_pos = None    # (3,) head position at activation
        self._robot_origin = None       # [x,y,z,r,p,y] arm pose at activation
        self._target_pose = None        # current Cartesian target (6 floats)
        self._gripper_pos = float(config.gripper_open)  # current gripper target

        self._fix_orientation = "free"  # 'free', 'wall', or 'floor'

        # Edge-detection flags
        self._prev_a = False
        self._prev_b = False
        self._prev_sprint = False
        self._prev_thumbstick_push_up = False
        self._prev_thumbstick_push_down = False
        self._prev_thumbstick_click = False

        # Camera streaming helpers
        self._display_cfg = None
        self._xr_need_local_img = False

    # ---------------------------------------------------------------
    # Features
    # ---------------------------------------------------------------

    @cached_property
    def action_features(self) -> dict:
        ft: dict[str, type] = {}
        for c in CART_NAMES:
            ft[f"{c}.pos"] = float
        ft[f"{GRIPPER_NAME}.pos"] = float
        return ft

    @cached_property
    def feedback_features(self) -> dict:
        # No structured feedback expected
        return {}

    # ---------------------------------------------------------------
    # Connection
    # ---------------------------------------------------------------

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_calibrated(self) -> bool:
        return True

    @property
    def teleop_active(self) -> bool:
        """
        Exposes whether teleoperation is currently active (A pressed started, B pressed stopped).
        Used by the recorder to split episodes on teleop events.
        """
        return self._teleop_active

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def connect(self, calibrate: bool = True) -> None:
        if self._connected:
            logger.warning(f"{self} is already connected.")
            return

        from televuer import TeleVuerWrapper
        from teleimager.image_client import ImageClient
        from xarm.wrapper import XArmAPI

        cfg = self.config

        # --- Read-only xArm connection (to capture poses) ---
        logger.info(f"Connecting read-only XArmAPI to {cfg.xarm_ip} ...")
        self._arm = XArmAPI(cfg.xarm_ip, is_radian=False)
        # Do NOT enable motion or change mode — this is read-only

        # Read initial robot pose to set as target (hold position until activated)
        code, init_pose = self._arm.get_position(is_radian=False)
        if code != 0 or init_pose is None:
            raise RuntimeError(f"Failed to read initial xArm pose, code={code}")
        self._target_pose = list(init_pose)
        logger.info(f"xArm initial pose: {[f'{v:.2f}' for v in init_pose]}")

        # --- ImageClient ---
        logger.info(f"Connecting ImageClient to {cfg.img_server_ip} ...")
        self._img_client = ImageClient(host=cfg.img_server_ip)
        camera_config = self._img_client.get_cam_config()

        # Determine display camera (same logic as original script)
        head_cfg = camera_config.get("head_camera", {})
        if head_cfg.get("enable_webrtc") or head_cfg.get("enable_zmq"):
            self._display_cfg = head_cfg
        else:
            self._display_cfg = camera_config.get("right_wrist_camera", {})

        self._xr_need_local_img = not (
            cfg.display_mode == "pass-through"
            or self._display_cfg.get("enable_webrtc", False)
        )

        # Wrist overlay URLs (used in immersive-wrist mode)
        left_wrist_cfg = camera_config.get("left_wrist_camera", {})
        right_wrist_cfg = camera_config.get("right_wrist_camera", {})
        left_wrist_webrtc_url = (
            f"https://{cfg.img_server_ip}:{left_wrist_cfg['webrtc_port']}/offer"
            if left_wrist_cfg.get("enable_webrtc")
            else None
        )
        right_wrist_webrtc_url = (
            f"https://{cfg.img_server_ip}:{right_wrist_cfg['webrtc_port']}/offer"
            if right_wrist_cfg.get("enable_webrtc")
            else None
        )

        # --- TeleVuerWrapper ---
        logger.info("Initializing TeleVuerWrapper ...")
        self._tv_wrapper = TeleVuerWrapper(
            use_hand_tracking=cfg.input_mode == "hand",
            binocular=self._display_cfg.get("binocular", False),
            img_shape=self._display_cfg.get("image_shape", [480, 640]),
            display_mode=cfg.display_mode,
            zmq=self._display_cfg.get("enable_zmq", False),
            webrtc=self._display_cfg.get("enable_webrtc", False),
            webrtc_url=f"https://{cfg.img_server_ip}:{self._display_cfg.get('webrtc_port', 8443)}/offer",
            left_wrist_webrtc_url=left_wrist_webrtc_url,
            right_wrist_webrtc_url=right_wrist_webrtc_url,
        )

        self._connected = True
        logger.info(f"{self} connected and ready. Press A on right controller to start.")

    # ---------------------------------------------------------------
    # get_action — the heart of teleop
    # ---------------------------------------------------------------

    def get_action(self) -> dict[str, Any]:
        if not self._connected:
            raise ConnectionError(f"{self} is not connected.")

        cfg = self.config

        # Stream image to XR headset if needed
        self._maybe_stream_image()

        # Get VR tracking data
        tele_data = self._tv_wrapper.get_tele_data()

        # ---- A button: start teleop (rising edge) ----
        a_now = tele_data.right_ctrl_aButton
        if a_now and not self._prev_a and not self._teleop_active:
            self._vr_origin = tele_data.right_wrist_pose.copy()
            self._head_origin_pos = tele_data.head_pose[:3, 3].copy()
            code, cur = self._arm.get_position(is_radian=False)
            if code == 0 and cur is not None:
                self._robot_origin = list(cur)
                self._teleop_active = True
                self._target_pose = list(self._robot_origin)
                logger.info("Teleoperation STARTED")
            else:
                logger.warning(f"Cannot read robot pose (code={code}), start aborted")
        self._prev_a = a_now

        # ---- B button: stop teleop (rising edge) ----
        b_now = tele_data.right_ctrl_bButton
        if b_now and not self._prev_b and self._teleop_active:
            self._teleop_active = False
            self._fix_orientation = "free"
            logger.info("Teleoperation STOPPED")
        self._prev_b = b_now

        # ---- Thumbstick push up (y < -0.7): LOCK orientation to WALL ----
        left_y = (
            tele_data.left_ctrl_thumbstickValue[1]
            if hasattr(tele_data, "left_ctrl_thumbstickValue")
            else 0.0
        )
        right_y = (
            tele_data.right_ctrl_thumbstickValue[1]
            if hasattr(tele_data, "right_ctrl_thumbstickValue")
            else 0.0
        )

        thumbstick_push_up_now = (left_y < -0.7) or (right_y < -0.7)
        if thumbstick_push_up_now and not self._prev_thumbstick_push_up and self._fix_orientation != "wall":
            self._fix_orientation = "wall"
            logger.info("Orientation LOCKED (wall)")
        self._prev_thumbstick_push_up = thumbstick_push_up_now

        # ---- Thumbstick push down (y > 0.7): LOCK orientation to FLOOR ----
        thumbstick_push_down_now = (left_y > 0.7) or (right_y > 0.7)
        if (
            thumbstick_push_down_now
            and not self._prev_thumbstick_push_down
            and self._fix_orientation != "floor"
        ):
            self._fix_orientation = "floor"
            logger.info("Orientation LOCKED (floor)")
        self._prev_thumbstick_push_down = thumbstick_push_down_now

        # ---- Thumbstick click: UNLOCK orientation ----
        thumbstick_click_now = tele_data.right_ctrl_thumbstick or tele_data.left_ctrl_thumbstick
        if (
            thumbstick_click_now
            and not self._prev_thumbstick_click
            and self._fix_orientation != "free"
        ):
            self._fix_orientation = "free"
            # Re-anchor on unlock so VR tracking resumes from the fixed orientation
            if self._teleop_active and self._target_pose is not None:
                self._vr_origin = tele_data.right_wrist_pose.copy()
                self._head_origin_pos = tele_data.head_pose[:3, 3].copy()
                self._robot_origin = list(self._target_pose)
            logger.info("Orientation UNLOCKED (free)")
        self._prev_thumbstick_click = thumbstick_click_now

        # ---- Gripper: proportional from squeeze value ----
        squeeze_val = tele_data.right_ctrl_squeezeValue
        self._gripper_pos = float(cfg.gripper_open * (1.0 - squeeze_val))

        # ---- Compute Cartesian target when active ----
        if (
            self._teleop_active
            and self._vr_origin is not None
            and self._robot_origin is not None
        ):
            current_vr = tele_data.right_wrist_pose

            # Cancel out headset translation
            head_compensation = tele_data.head_pose[:3, 3] - self._head_origin_pos

            # Sprint mode: double translation scale when either trigger is pressed
            sprint = tele_data.right_ctrl_trigger or tele_data.left_ctrl_trigger
            if sprint != self._prev_sprint:
                # Reset reference to current pose so scale change doesn't cause a jump
                self._vr_origin = current_vr.copy()
                self._head_origin_pos = tele_data.head_pose[:3, 3].copy()
                self._robot_origin = list(self._target_pose)
                self._prev_sprint = sprint
            scale = cfg.translation_scale * (2.0 if sprint else 1.0)

            delta_pos = (current_vr[:3, 3] + head_compensation - self._vr_origin[:3, 3]) * scale

            # Rotation delta via proper matrix composition
            delta_rot = current_vr[:3, :3] @ self._vr_origin[:3, :3].T

            # Opposite mode: operator faces the robot, invert x and y
            if cfg.opposite:
                delta_pos[0] = -delta_pos[0]
                delta_pos[1] = -delta_pos[1]
                _Rz = np.diag([-1.0, -1.0, 1.0])
                delta_rot = _Rz @ delta_rot @ _Rz

            target_pos = np.array(self._robot_origin[:3]) + delta_pos
            robot_origin_rot = Rotation.from_euler(
                "xyz", self._robot_origin[3:], degrees=True
            ).as_matrix()
            target_rot = delta_rot @ robot_origin_rot
            target_rpy = Rotation.from_matrix(target_rot).as_euler("xyz", degrees=True)

            # Smoothly blend orientation toward active lock target
            if self._fix_orientation != "free" and self._target_pose is not None:
                cur_rot = Rotation.from_euler("xyz", self._target_pose[3:], degrees=True)
                target_euler = (
                    list(cfg.fixed_wall_rpy)
                    if self._fix_orientation == "wall"
                    else list(cfg.fixed_floor_rpy)
                )
                goal = Rotation.from_euler("xyz", target_euler, degrees=True)
                step = Rotation.from_rotvec(
                    (goal * cur_rot.inv()).as_rotvec() * cfg.orientation_slerp_alpha
                )
                target_rpy = (step * cur_rot).as_euler("xyz", degrees=True)

            self._target_pose = list(target_pos) + list(target_rpy)

        # ---- Build action dict ----
        action: dict[str, Any] = {}
        if self._target_pose is not None:
            for i, c in enumerate(CART_NAMES):
                action[f"{c}.pos"] = float(self._target_pose[i])
        else:
            for c in CART_NAMES:
                action[f"{c}.pos"] = 0.0
        action[f"{GRIPPER_NAME}.pos"] = self._gripper_pos

        return action

    # ---------------------------------------------------------------
    # send_feedback
    # ---------------------------------------------------------------

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        # Feedback is not used for XR teleoperation (images are streamed
        # directly in get_action via _maybe_stream_image).
        pass

    # ---------------------------------------------------------------
    # Disconnect
    # ---------------------------------------------------------------

    def disconnect(self) -> None:
        if not self._connected:
            return

        if self._tv_wrapper is not None:
            try:
                self._tv_wrapper.close()
            except Exception as e:
                logger.warning(f"Failed to close TeleVuerWrapper: {e}")
            self._tv_wrapper = None

        if self._img_client is not None:
            try:
                self._img_client.close()
            except Exception as e:
                logger.warning(f"Failed to close ImageClient: {e}")
            self._img_client = None

        if self._arm is not None:
            try:
                self._arm.disconnect()
            except Exception as e:
                logger.warning(f"Failed to disconnect read-only XArmAPI: {e}")
            self._arm = None

        self._connected = False
        self._teleop_active = False
        logger.info(f"{self} disconnected.")

    # ---------------------------------------------------------------
    # Helpers
    # ---------------------------------------------------------------

    def _maybe_stream_image(self) -> None:
        """Stream a camera frame to the XR headset if local ZMQ streaming is needed."""
        if (
            self._display_cfg is None
            or not self._display_cfg.get("enable_zmq", False)
            or not self._xr_need_local_img
        ):
            return

        try:
            # Use the same camera selection logic as the original script
            if self._display_cfg is not None and self._display_cfg.get("enable_zmq"):
                # Determine which camera to stream
                camera_config = self._img_client.get_cam_config()
                right_wrist_cfg = camera_config.get("right_wrist_camera", {})
                if self._display_cfg is right_wrist_cfg:
                    img, _ = self._img_client.get_right_wrist_frame()
                else:
                    img, _ = self._img_client.get_head_frame()
                self._tv_wrapper.render_to_xr(img)
        except Exception as e:
            logger.debug(f"Failed to stream image to XR: {e}")
