from dataclasses import dataclass

from lerobot.teleoperators.config import TeleoperatorConfig


@TeleoperatorConfig.register_subclass("xr_teleoperator")
@dataclass
class XRTeleoperatorConfig(TeleoperatorConfig):
    # xArm IP (read-only connection to query current robot state)
    xarm_ip: str = "192.168.1.230"

    # Image server IP for camera streaming
    img_server_ip: str = "192.168.123.232"

    # XR input tracking mode
    input_mode: str = "controller"   # 'hand' or 'controller'

    # XR display mode
    display_mode: str = "immersive"  # 'immersive', 'ego', 'pass-through', 'immersive-wrist'

    # When True, operator faces the robot (inverts x/y axes)
    opposite: bool = False

    # VR position scale: VR meters -> xArm mm
    translation_scale: float = 1000.0

    # Orientation slerp blending factor (for fixed-orientation modes)
    orientation_slerp_alpha: float = 0.015

    # Gripper range
    gripper_open: int = 850
    gripper_closed: int = 0

    # Fixed end-effector orientation presets (RPY in degrees)
    fixed_wall_rpy: tuple[float, float, float] = (134.2, -88.5, -130.8)
    fixed_floor_rpy: tuple[float, float, float] = (180.0, 0.0, 180.0)
