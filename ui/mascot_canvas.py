"""High-craft 2D procedural QPainter desktop mascot (scholar owl-bot spirit).

Designed on a normalized 140x140 logical coordinate grid centered at (70, 72)
so it renders razor-sharp at any DPI and any user scale (56 px .. 168 px):
- Sculpted ceramic/obsidian body with soft owl-like ear tufts + optional mortarboard cap
- Glossy dark visor face with animated glass sheen
- Real-time cursor-tracking eyes with natural random blinking & smooth state expressions
- Live 5-bar audio-reactive equalizer mouth while listening
- Articulated floating hover-wings that bob, trail drag velocity, and wave on hover
- Spring squash-and-stretch bounce, velocity tilt, and floating ground shadow
- Clean state indicators: acoustic rings, orbiting thinking dots, tool badge, '!' pip,
  happy sparkles, coral error pulse, and drifting sleep 'z's
"""

from __future__ import annotations

import math
import random
from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QCursor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QRadialGradient,
)
from PySide6.QtWidgets import QWidget

from .states import MascotState, MascotTheme, THEMES, TOOL_BADGES


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


class MascotCanvas(QWidget):
    """Pure QPainter animated 2D mascot widget with zero external asset dependencies."""

    BASE_GRID = 140.0

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setMouseTracking(True)

        self.state: MascotState = MascotState.IDLE
        self.theme: MascotTheme = THEMES["obsidian"]
        self.active_tool: str = "moodle"
        self.show_cap: bool = True
        self.hovered: bool = False
        self.audio_level: float = 0.0
        self.simulate_audio: bool = True
        self.speaking: bool = False
        self.speech_level: float = 0.0
        self._mouth_open: float = 0.0

        # Continuous animation state
        self._t: float = 0.0
        self._state_t: float = 0.0
        self._look_x: float = 0.0
        self._look_y: float = 0.0
        self._blink_timer: float = random.uniform(2.2, 4.4)
        self._blink_prog: float = 0.0  # 0 = open, 1 = mid-blink closed
        self._blinking: bool = False

        # Spring physics (squash-stretch, drag tilt, hover wave, hop)
        self._scale_x: float = 1.0
        self._scale_y: float = 1.0
        self._vel_sx: float = 0.0
        self._vel_sy: float = 0.0
        self._tilt_deg: float = 0.0
        self._target_tilt: float = 0.0
        self._wave_t: float = 0.0
        self._hop_y: float = 0.0
        self._bars: list[float] = [0.22] * 5
        self._dim_alpha: float = 1.0

    # -- public API ----------------------------------------------------------
    def set_state(self, new_state: MascotState, tool: Optional[str] = None, bounce: bool = True):
        if tool:
            self.active_tool = tool if tool in TOOL_BADGES else "moodle"
        if new_state != self.state:
            self.state = new_state
            self._state_t = 0.0
            if bounce:
                if new_state in (MascotState.HAPPY, MascotState.NEEDS_APPROVAL):
                    self.trigger_bounce(0.18)
                elif new_state == MascotState.SLEEPING:
                    self.trigger_bounce(-0.08)
                else:
                    self.trigger_bounce(0.10)
        self.update()

    def set_theme(self, theme_key: str):
        self.theme = THEMES.get(theme_key, THEMES["obsidian"])
        self.trigger_bounce(0.08)
        self.update()

    def set_show_cap(self, enabled: bool):
        self.show_cap = bool(enabled)
        self.trigger_bounce(0.08)
        self.update()

    def set_hovered(self, hovered: bool):
        if hovered and not self.hovered and self.state not in (MascotState.SLEEPING,):
            self._wave_t = 0.72  # friendly right-wing wave
            self.trigger_bounce(0.07)
        self.hovered = hovered
        self.update()

    def set_drag_velocity(self, vx: float):
        """Tilt body smoothly when dragged horizontally across the screen."""
        self._target_tilt = _clamp(vx * 0.55, -18.0, 18.0)

    def trigger_bounce(self, strength: float = 0.14):
        """Apply squash-and-stretch impulse (positive = pop tall, negative = soft squish)."""
        self._vel_sy += strength * 14.0
        self._vel_sx -= strength * 11.0

    def step(self, dt: float = 0.020):
        """Advance all procedural animation timers and springs."""
        dt = _clamp(dt, 0.004, 0.060)
        self._t += dt
        self._state_t += dt

        # Damped spring for squash-and-stretch
        k, damp = 175.0, 14.5
        self._vel_sx += ((1.0 - self._scale_x) * k - self._vel_sx * damp) * dt
        self._vel_sy += ((1.0 - self._scale_y) * k - self._vel_sy * damp) * dt
        self._scale_x = _clamp(self._scale_x + self._vel_sx * dt, 0.80, 1.24)
        self._scale_y = _clamp(self._scale_y + self._vel_sy * dt, 0.80, 1.24)

        # Tilt spring recovery
        self._tilt_deg = _lerp(self._tilt_deg, self._target_tilt, min(1.0, dt * 13.0))
        self._target_tilt = _lerp(self._target_tilt, 0.0, min(1.0, dt * 10.0))

        # Hover wing-wave decay
        if self._wave_t > 0.0:
            self._wave_t = max(0.0, self._wave_t - dt)

        # Attention double-hop in NEEDS_APPROVAL
        if self.state == MascotState.NEEDS_APPROVAL:
            cyc = self._state_t % 2.4
            if cyc < 0.34:
                self._hop_y = -math.sin(cyc / 0.34 * math.pi) * 6.5
            elif 0.42 < cyc < 0.70:
                self._hop_y = -math.sin((cyc - 0.42) / 0.28 * math.pi) * 4.0
            else:
                self._hop_y = _lerp(self._hop_y, 0.0, min(1.0, dt * 12.0))
        elif self.state == MascotState.HAPPY:
            self._hop_y = -abs(math.sin(self._state_t * 6.0)) * 4.2 * math.exp(-self._state_t * 0.65)
        else:
            self._hop_y = _lerp(self._hop_y, 0.0, min(1.0, dt * 12.0))

        # Gentle dimming when sleeping
        target_dim = 0.78 if self.state == MascotState.SLEEPING else 1.0
        self._dim_alpha = _lerp(self._dim_alpha, target_dim, min(1.0, dt * 5.0))

        # Natural randomized blink (idle, listening, working, approval)
        if self.state in (MascotState.IDLE, MascotState.LISTENING, MascotState.WORKING, MascotState.NEEDS_APPROVAL):
            if not self._blinking:
                self._blink_timer -= dt
                if self._blink_timer <= 0.0:
                    self._blinking = True
                    self._blink_prog = 0.0
            else:
                self._blink_prog += dt * 7.8
                if self._blink_prog >= 1.0:
                    self._blinking = False
                    self._blink_prog = 0.0
                    # Occasional natural double-blink
                    self._blink_timer = 0.20 if random.random() < 0.14 else random.uniform(2.6, 5.4)
        else:
            self._blinking = False
            self._blink_prog = 0.0

        # Smooth gaze / global cursor eye-tracking
        gx, gy = self._desired_gaze()
        self._look_x = _lerp(self._look_x, gx, min(1.0, dt * 9.5))
        self._look_y = _lerp(self._look_y, gy, min(1.0, dt * 9.5))

        # Lip-sync: smooth mouth opening toward live TTS loudness (fast attack, slower release)
        if self.speaking and self.state not in (MascotState.LISTENING, MascotState.SLEEPING, MascotState.ERROR):
            flutter = 0.82 + 0.18 * math.sin(self._t * 21.0)
            target_open = _clamp((self.speech_level ** 0.7) * 1.25 * flutter, 0.0, 1.0)
        else:
            target_open = 0.0
        rate = 26.0 if target_open > self._mouth_open else 11.0
        self._mouth_open = _lerp(self._mouth_open, target_open, min(1.0, dt * rate))

        # Audio waveform bars (real audio_level or lively synthetic speech wave in demo mode)
        if self.state == MascotState.LISTENING:
            if self.audio_level > 0.004:
                amp = _clamp((self.audio_level * 12.0) ** 0.75, 0.12, 1.0)
            elif self.simulate_audio:
                cadence = 0.5 + 0.5 * math.sin(self._t * 3.1) * math.cos(self._t * 1.4)
                burst = 0.5 + 0.5 * math.sin(self._t * 8.4)
                amp = _clamp(0.24 + 0.68 * cadence * (0.45 + 0.55 * burst), 0.15, 0.96)
            else:
                amp = 0.15
            for i in range(5):
                dist = abs(i - 2) / 2.0
                env = 1.0 - 0.42 * dist * dist
                wave = 0.55 + 0.45 * math.sin(self._t * (9.5 + i * 1.4) + i * 1.35)
                target_b = _clamp(0.18 + amp * wave * env, 0.18, 1.0)
                alpha = 0.46 if target_b > self._bars[i] else 0.24
                self._bars[i] += (target_b - self._bars[i]) * alpha
        else:
            for i in range(5):
                self._bars[i] = _lerp(self._bars[i], 0.18, min(1.0, dt * 10.0))

        self.update()

    def _desired_gaze(self) -> tuple[float, float]:
        if self.state == MascotState.THINKING:
            return 2.6 + 0.6 * math.sin(self._t * 1.8), -2.4
        if self.state == MascotState.WORKING:
            # Subtle reading scan left-to-right across a document
            scan = math.sin(self._t * 3.4) * 2.8
            return scan, 0.7
        if self.state == MascotState.SLEEPING:
            return 0.0, 1.6
        if self.state == MascotState.HAPPY:
            return 0.0, -0.4
        if self.state == MascotState.ERROR:
            return 0.0, 0.4

        # Track the user's actual desktop mouse cursor smoothly
        try:
            center_g = self.mapToGlobal(self.rect().center())
            cpos = QCursor.pos()
            dx = float(cpos.x() - center_g.x())
            dy = float(cpos.y() - center_g.y())
            dist = math.hypot(dx, dy)
            if dist < 12.0:
                return 0.0, 0.0
            strength = _clamp(dist / 260.0, 0.0, 1.0)
            max_x = 3.4 if self.state == MascotState.IDLE else 2.6
            max_y = 2.4 if self.state == MascotState.IDLE else 1.8
            return (dx / dist) * max_x * strength, (dy / dist) * max_y * strength
        except Exception:
            return 0.0, 0.0

    # -- painting ------------------------------------------------------------
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.TextAntialiasing, True)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)

        side = float(min(self.width(), self.height()))
        if side < 12.0:
            return
        scale = side / self.BASE_GRID
        p.translate((self.width() - side) * 0.5, (self.height() - side) * 0.5)
        p.scale(scale, scale)
        p.setOpacity(self._dim_alpha)

        cx, cy = 70.0, 74.0
        # Gentle floating bob + state-specific vertical/horizontal motion
        bob_amp = 1.6 if self.state == MascotState.SLEEPING else (3.1 if self.state == MascotState.IDLE else 2.5)
        bob_spd = 1.4 if self.state == MascotState.SLEEPING else 2.4
        bob = math.sin(self._t * bob_spd) * bob_amp
        if self.state == MascotState.SLEEPING:
            bob += 4.5  # settle slightly lower while napping

        shake_x = 0.0
        if self.state == MascotState.ERROR and self._state_t < 0.7:
            shake_x = math.sin(self._state_t * 36.0) * 3.8 * math.exp(-self._state_t * 4.5)

        cur_cx = cx + shake_x
        cur_cy = cy + bob + self._hop_y

        # 1. Floating ground shadow
        self._draw_shadow(p, cx, 117.5, bob + self._hop_y)

        # 2. Ambient state aura / acoustic rings behind body
        self._draw_aura(p, cur_cx, cur_cy)

        # 3. Character transform (tilt + squash-and-stretch + breathing)
        p.save()
        p.translate(cur_cx, cur_cy)
        state_tilt = 0.0
        if self.state == MascotState.THINKING:
            state_tilt = 5.5 * math.sin(self._t * 1.1 + 0.5) + 3.5
        elif self.state == MascotState.SLEEPING:
            state_tilt = -5.0 + math.sin(self._t * 1.1) * 1.2
        elif self.hovered and self.state == MascotState.IDLE:
            state_tilt = self._look_x * 0.9
        p.rotate(self._tilt_deg + state_tilt)

        breath = 0.022 * math.sin(self._t * 1.4) if self.state == MascotState.SLEEPING else 0.008 * math.sin(self._t * 2.4 + 0.8)
        p.scale(self._scale_x * (1.0 + breath * 0.6), self._scale_y * (1.0 - breath * 0.5))

        # 4. Articulated floating side hover-wings
        self._draw_wings(p)

        # 5. Sculpted body shell with owl ear-tufts
        self._draw_body(p)

        # 6. Optional sleek scholar mortarboard cap (or floating crest dot)
        if self.show_cap:
            self._draw_scholar_cap(p)
        else:
            self._draw_crest_dot(p)

        # 7. Glossy curved visor face + eyes + mouth/waveform
        self._draw_visor_and_face(p)

        p.restore()

        # 8. Foreground floating overlays (thinking dots, tool badge, '!' pip, sparkles, zzz)
        self._draw_overlays(p, cur_cx, cur_cy)

    def _draw_shadow(self, p: QPainter, cx: float, y: float, lift: float):
        # lift < 0 means higher up -> slightly wider & fainter shadow
        h_fac = _clamp(1.0 + lift * 0.025, 0.72, 1.18)
        rx = 27.0 * h_fac * self._scale_x
        ry = 5.6 * h_fac
        alpha = int(_clamp(72 * h_fac, 32, 92))
        grad = QRadialGradient(QPointF(cx, y), rx)
        grad.setColorAt(0.0, QColor(0, 0, 0, alpha))
        grad.setColorAt(0.55, QColor(0, 0, 0, int(alpha * 0.42)))
        grad.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.save()
        p.setPen(Qt.NoPen)
        p.setBrush(grad)
        p.drawEllipse(QPointF(cx, y), rx, ry)
        p.restore()

    def _draw_aura(self, p: QPainter, cx: float, cy: float):
        th = self.theme
        glow = QColor(th.eye_glow)
        if self.state == MascotState.ERROR:
            glow = QColor("#ff6961")
        elif self.state == MascotState.HAPPY:
            glow = QColor("#fde68a")
        elif self.state == MascotState.NEEDS_APPROVAL:
            glow = QColor("#38bdf8")
        elif self.state == MascotState.WORKING:
            _, _, hex_c = TOOL_BADGES.get(self.active_tool, ("M", "Moodle", "#f59e0b"))
            glow = QColor(hex_c)

        base_alpha = 20 if self.state == MascotState.IDLE else 42
        if self.hovered:
            base_alpha += 16
        if self.state == MascotState.SLEEPING:
            base_alpha = 12
        r_glow = 46.0 + (8.0 * max(self._bars) if self.state == MascotState.LISTENING else 2.5 * math.sin(self._t * 2.2))

        rg = QRadialGradient(QPointF(cx, cy), r_glow)
        c0 = QColor(glow)
        c0.setAlpha(base_alpha)
        rg.setColorAt(0.25, c0)
        rg.setColorAt(1.0, QColor(glow.red(), glow.green(), glow.blue(), 0))
        p.setPen(Qt.NoPen)
        p.setBrush(rg)
        p.drawEllipse(QPointF(cx, cy), r_glow, r_glow)

        # Pulsing acoustic rings while actively listening
        if self.state == MascotState.LISTENING:
            energy = sum(self._bars) / 5.0
            for k in range(2):
                phase = (self._t * 0.95 + k * 0.5) % 1.0
                rr = 35.0 + phase * (20.0 + 9.0 * energy)
                ra = int((1.0 - phase) * (55 + 65 * energy))
                pen = QPen(QColor(glow.red(), glow.green(), glow.blue(), ra), 1.45)
                p.setPen(pen)
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(QPointF(cx, cy), rr, rr * 0.96)

    def _draw_wings(self, p: QPainter):
        th = self.theme
        flap = math.sin(self._t * 2.4 - 0.6) * 6.0
        if self.state == MascotState.HAPPY:
            flap = math.sin(self._t * 14.0) * 18.0 - 10.0
        elif self.state == MascotState.NEEDS_APPROVAL:
            flap = math.sin(self._t * 9.0) * 12.0 - 6.0
        elif self.state == MascotState.SLEEPING:
            flap = 12.0

        drag_lag = _clamp(self._tilt_deg * 0.65, -14.0, 14.0)
        wave_extra = -36.0 + math.sin(self._wave_t * 26.0) * 18.0 if self._wave_t > 0.0 else 0.0

        for side in (-1, 1):
            p.save()
            wx = side * 34.5
            wy = 4.0 + (2.0 if self.state == MascotState.SLEEPING else 0.0)
            p.translate(wx, wy)
            ang = side * (16.0 + flap) - drag_lag
            if side == 1 and self._wave_t > 0.0:
                ang = wave_extra
            p.rotate(ang)

            wg = QLinearGradient(0, -11, 0, 12)
            wg.setColorAt(0.0, QColor(th.wing_top))
            wg.setColorAt(1.0, QColor(th.wing_bot))
            rim = QColor(th.body_rim)
            rim.setAlpha(90 if th.key != "pearl" else 200)
            p.setPen(QPen(rim, 1.0))
            p.setBrush(wg)

            # Smooth curved mini hover-wing capsule
            path = QPainterPath()
            if side == -1:
                path.moveTo(4.0, -9.5)
                path.cubicTo(-4.0, -10.5, -7.2, 2.0, -2.5, 11.0)
                path.cubicTo(1.8, 12.2, 5.2, 5.0, 4.0, -9.5)
            else:
                path.moveTo(-4.0, -9.5)
                path.cubicTo(4.0, -10.5, 7.2, 2.0, 2.5, 11.0)
                path.cubicTo(-1.8, 12.2, -5.2, 5.0, -4.0, -9.5)
            p.drawPath(path)
            p.restore()

    def _draw_body(self, p: QPainter):
        th = self.theme
        # Sculpted rounded owl-bot silhouette with two sleek curved top ear-tufts
        body = QPainterPath()
        body.moveTo(0.0, -29.0)
        # Right ear tuft
        body.cubicTo(8.5, -29.0, 14.5, -35.8, 21.0, -33.2)
        body.cubicTo(25.2, -31.5, 25.0, -23.0, 27.6, -16.5)
        # Right cheek & tapered belly
        body.cubicTo(31.8, -6.5, 32.0, 11.0, 25.5, 22.0)
        body.cubicTo(19.6, 31.8, 9.8, 34.5, 0.0, 34.5)
        # Left belly & cheek (exact mirror)
        body.cubicTo(-9.8, 34.5, -19.6, 31.8, -25.5, 22.0)
        body.cubicTo(-32.0, 11.0, -31.8, -6.5, -27.6, -16.5)
        # Left ear tuft
        body.cubicTo(-25.0, -23.0, -25.2, -31.5, -21.0, -33.2)
        body.cubicTo(-14.5, -35.8, -8.5, -29.0, 0.0, -29.0)
        body.closeSubpath()

        # Soft outer contrast stroke so dark themes also stand out on dark editors
        if th.key == "pearl":
            p.setPen(QPen(QColor(15, 23, 42, 48), 2.2))
        else:
            p.setPen(QPen(QColor(0, 0, 0, 130), 2.2))
        p.setBrush(Qt.NoBrush)
        p.drawPath(body)

        # Ceramic radial gradient fill
        bg = QRadialGradient(QPointF(-8.0, -18.0), 58.0)
        bg.setColorAt(0.0, QColor(th.body_top))
        bg.setColorAt(0.55, QColor(th.body_mid))
        bg.setColorAt(1.0, QColor(th.body_bot))
        p.setPen(Qt.NoPen)
        p.setBrush(bg)
        p.drawPath(body)

        # Subtle glossy top glass sheen clipped inside silhouette
        p.save()
        p.setClipPath(body)
        sheen = QLinearGradient(0, -35, 0, -5)
        sheen.setColorAt(0.0, QColor(255, 255, 255, 48 if th.key != "pearl" else 130))
        sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.setBrush(sheen)
        p.drawEllipse(QRectF(-26, -38, 52, 28))

        # Soft belly light reflection (subtle cute scholar chest accent)
        belly = QRadialGradient(QPointF(0.0, 26.0), 17.0)
        bc = QColor(th.eye_glow)
        bc.setAlpha(28 if th.key != "pearl" else 34)
        belly.setColorAt(0.0, bc)
        belly.setColorAt(1.0, QColor(bc.red(), bc.green(), bc.blue(), 0))
        p.setBrush(belly)
        p.drawEllipse(QPointF(0.0, 25.0), 17.0, 10.0)
        p.restore()

        # Tiny sleek chest tie / emblem pip (3 subtle chevron bars / diamond)
        pip_c = QColor(th.eye_glow)
        pip_c.setAlpha(150 if self.state != MascotState.SLEEPING else 60)
        p.setPen(Qt.NoPen)
        p.setBrush(pip_c)
        p.drawRoundedRect(QRectF(-5.5, 21.8, 11.0, 2.2), 1.1, 1.1)

        # Crisp 1.15px rim highlight
        rim = QColor(th.body_rim)
        rim.setAlpha(95 if th.key != "pearl" else 230)
        if self.hovered:
            rim.setAlpha(min(255, rim.alpha() + 55))
        p.setPen(QPen(rim, 1.15))
        p.setBrush(Qt.NoBrush)
        p.drawPath(body)

    def _draw_scholar_cap(self, p: QPainter):
        """Draw a sleek tilted minimalist graduation mortarboard perched between the ears."""
        th = self.theme
        p.save()
        p.translate(0.0, -33.6)
        p.rotate(-6.0 + math.sin(self._t * 2.4) * 1.6)

        # Base skullband
        p.setPen(QPen(QColor(th.cap_trim).lighter(110), 0.7))
        p.setBrush(QColor(th.cap_fill))
        p.drawRoundedRect(QRectF(-10.0, -3.5, 20.0, 5.2), 2.2, 2.2)

        # Diamond board
        board = QPolygonF([
            QPointF(0.0, -11.5),
            QPointF(18.5, -5.2),
            QPointF(0.0, 0.8),
            QPointF(-18.5, -5.2),
        ])
        bg = QLinearGradient(-14, -12, 14, 2)
        bg.setColorAt(0.0, QColor(th.cap_fill).lighter(155))
        bg.setColorAt(1.0, QColor(th.cap_fill))
        rim = QColor(th.cap_trim)
        rim.setAlpha(145)
        p.setPen(QPen(rim, 0.95, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.setBrush(bg)
        p.drawPolygon(board)

        # Tiny swinging tassel cord on the right tip
        swing = math.sin(self._t * 3.0) * 1.4 - self._tilt_deg * 0.14
        tassel_c = QColor("#fbbf24") if th.key == "pearl" else QColor(th.eye_glow)
        p.setPen(QPen(tassel_c, 1.15, Qt.SolidLine, Qt.RoundCap))
        tpath = QPainterPath()
        tpath.moveTo(0.0, -5.4)
        tpath.quadTo(11.0, -5.6, 17.2, -4.5)
        tpath.quadTo(18.2 + swing * 0.5, 1.2, 16.8 + swing, 6.2)
        p.drawPath(tpath)
        p.setPen(Qt.NoPen)
        p.setBrush(tassel_c)
        p.drawEllipse(QPointF(0.0, -5.4), 1.6, 1.2)
        p.drawEllipse(QPointF(16.8 + swing, 6.9), 1.9, 2.4)
        p.restore()

    def _draw_crest_dot(self, p: QPainter):
        """Minimalist floating diamond beacon when mortarboard cap is hidden."""
        c = QColor(self.theme.eye_glow)
        if self.state == MascotState.ERROR:
            c = QColor("#ff6961")
        pulse = 0.85 + 0.25 * math.sin(self._t * 4.0)
        y = -36.5 - math.sin(self._t * 2.4 + 0.4) * 1.2
        p.save()
        p.translate(0.0, y)
        p.scale(pulse, pulse)
        p.setPen(Qt.NoPen)
        glow = QColor(c)
        glow.setAlpha(70)
        p.setBrush(glow)
        p.drawEllipse(QPointF(0, 0), 5.2, 5.2)
        p.setBrush(QColor(self.theme.eye_core))
        diamond = QPolygonF([QPointF(0, -3.2), QPointF(2.6, 0), QPointF(0, 3.2), QPointF(-2.6, 0)])
        p.drawPolygon(diamond)
        p.restore()

    def _draw_visor_and_face(self, p: QPainter):
        th = self.theme
        vrect = QRectF(-23.5, -16.5, 47.0, 32.0)
        vpath = QPainterPath()
        vpath.addRoundedRect(vrect, 15.0, 15.0)

        vg = QLinearGradient(0, vrect.top(), 0, vrect.bottom())
        vg.setColorAt(0.0, QColor(th.visor_top))
        vg.setColorAt(1.0, QColor(th.visor_bot))
        p.setPen(QPen(QColor(th.visor_rim), 1.0))
        p.setBrush(vg)
        p.drawPath(vpath)

        # Subtle inner glass reflection & working scan shimmer
        p.save()
        p.setClipPath(vpath)
        ref = QLinearGradient(-22, -16, 12, 4)
        ref.setColorAt(0.0, QColor(255, 255, 255, 24))
        ref.setColorAt(0.45, QColor(255, 255, 255, 6))
        ref.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(ref)
        p.drawEllipse(QRectF(-28, -24, 48, 22))

        if self.state == MascotState.WORKING:
            sweep_x = -34.0 + ((self._t * 48.0) % 72.0)
            sg = QLinearGradient(sweep_x - 8, -16, sweep_x + 8, 16)
            sg.setColorAt(0.0, QColor(255, 255, 255, 0))
            sg.setColorAt(0.5, QColor(255, 255, 255, 26))
            sg.setColorAt(1.0, QColor(255, 255, 255, 0))
            p.setBrush(sg)
            p.drawRect(vrect)

        # Soft rosy cheeks in HAPPY or hover
        if self.state == MascotState.HAPPY or (self.hovered and self.state == MascotState.IDLE):
            bl = QColor(th.blush)
            bl.setAlpha(82 if self.state == MascotState.HAPPY else 38)
            p.setBrush(bl)
            p.drawEllipse(QPointF(-14.5 + self._look_x * 0.4, 5.8 + self._look_y * 0.3), 4.2, 2.3)
            p.drawEllipse(QPointF(14.5 + self._look_x * 0.4, 5.8 + self._look_y * 0.3), 4.2, 2.3)

        # Draw expressive eyes
        self._draw_eyes(p)

        # Draw mouth / live audio waveform
        self._draw_mouth(p)
        p.restore()

    def _draw_eyes(self, p: QPainter):
        th = self.theme
        eye_c = QColor("#ffe4e6") if self.state == MascotState.ERROR else QColor(th.eye_core)
        glow_c = QColor("#ff6961") if self.state == MascotState.ERROR else QColor(th.eye_glow)

        blink_scale = 1.0
        if self._blinking:
            blink_scale = max(0.10, abs(math.cos(self._blink_prog * math.pi)))

        ex_off = 9.8
        ey_base = -2.2 + self._look_y
        lx = -ex_off + self._look_x
        rx = ex_off + self._look_x

        if self.state == MascotState.HAPPY:
            # Cute upward happy crescent arcs (^ ^)
            for cx in (lx, rx):
                glow_pen = QPen(QColor(glow_c.red(), glow_c.green(), glow_c.blue(), 85), 5.2, Qt.SolidLine, Qt.RoundCap)
                core_pen = QPen(eye_c, 2.8, Qt.SolidLine, Qt.RoundCap)
                arc = QPainterPath()
                arc.moveTo(cx - 4.8, ey_base + 1.8)
                arc.quadTo(cx, ey_base - 5.2, cx + 4.8, ey_base + 1.8)
                p.setBrush(Qt.NoBrush)
                p.setPen(glow_pen)
                p.drawPath(arc)
                p.setPen(core_pen)
                p.drawPath(arc)
            return

        if self.state == MascotState.SLEEPING:
            # Calm closed curved eyelids
            for cx in (lx, rx):
                pen = QPen(QColor(eye_c.red(), eye_c.green(), eye_c.blue(), 175), 2.1, Qt.SolidLine, Qt.RoundCap)
                arc = QPainterPath()
                arc.moveTo(cx - 4.4, ey_base + 0.2)
                arc.quadTo(cx, ey_base + 3.6, cx + 4.4, ey_base + 0.2)
                p.setBrush(Qt.NoBrush)
                p.setPen(pen)
                p.drawPath(arc)
            return

        for side, cx in ((-1, lx), (1, rx)):
            ew, eh = 6.8, 9.6
            tilt = 0.0
            if self.state == MascotState.LISTENING:
                ew, eh = 7.2, 10.8
            elif self.state == MascotState.NEEDS_APPROVAL:
                ew, eh = 7.6, 11.2
            elif self.state == MascotState.THINKING:
                # Curious asymmetric eyes (left slightly squinted, right wide)
                eh = 6.8 if side == -1 else 10.0
                ew = 7.0
            elif self.state == MascotState.WORKING:
                # Focused horizontal capsules scanning the document
                ew, eh = 7.8, 5.4
            elif self.state == MascotState.ERROR:
                ew, eh = 7.2, 7.6
                tilt = side * -18.0

            eh_b = max(1.5, eh * blink_scale)

            p.save()
            p.translate(cx, ey_base)
            if tilt:
                p.rotate(tilt)

            # Soft radial eye bloom
            eg = QRadialGradient(QPointF(0, 0), max(ew, eh_b) * 1.25)
            gc = QColor(glow_c)
            gc.setAlpha(95 if self.state in (MascotState.LISTENING, MascotState.NEEDS_APPROVAL) else 65)
            eg.setColorAt(0.0, gc)
            eg.setColorAt(1.0, QColor(gc.red(), gc.green(), gc.blue(), 0))
            p.setPen(Qt.NoPen)
            p.setBrush(eg)
            p.drawEllipse(QPointF(0, 0), ew * 1.25, eh_b * 1.15)

            # Crisp bright eye capsule
            p.setBrush(eye_c)
            p.drawRoundedRect(QRectF(-ew * 0.5, -eh_b * 0.5, ew, eh_b), ew * 0.48, min(ew, eh_b) * 0.48)

            # Tiny subtle catchlight sparkle inside open eyes
            if eh_b >= 5.0:
                p.setBrush(QColor(255, 255, 255, 220))
                p.drawEllipse(QPointF(-ew * 0.16, -eh_b * 0.22), 1.35, 1.35)
            p.restore()

    def _draw_mouth(self, p: QPainter):
        th = self.theme
        mx = self._look_x * 0.45
        my = 8.4 + self._look_y * 0.28
        c = QColor(th.eye_core)

        if self.state == MascotState.LISTENING:
            # Sleek 5-bar live audio-reactive waveform mouth
            bw, gap = 1.9, 1.5
            total_w = 5 * bw + 4 * gap
            x0 = mx - total_w * 0.5
            p.setPen(Qt.NoPen)
            for i, val in enumerate(self._bars):
                bh = max(1.8, val * 7.8)
                bc = QColor(c)
                bc.setAlpha(int(145 + 110 * val))
                p.setBrush(bc)
                p.drawRoundedRect(QRectF(x0 + i * (bw + gap), my - bh * 0.5, bw, bh), bw * 0.5, bw * 0.5)
            return

        if self.speaking and self._mouth_open > 0.04 and self.state not in (
            MascotState.SLEEPING, MascotState.ERROR, MascotState.NEEDS_APPROVAL
        ):
            # Talking mouth: rounded opening whose height follows the voice loudness
            w = 4.6 + 1.2 * self._mouth_open
            h = 1.2 + 6.4 * self._mouth_open
            c.setAlpha(235)
            p.setPen(Qt.NoPen)
            p.setBrush(c)
            p.drawRoundedRect(QRectF(mx - w, my - h * 0.5 + 0.6, w * 2.0, h), min(w, h * 0.5), min(w, h * 0.5))
            return

        if self.state == MascotState.HAPPY:
            m = QPainterPath()
            m.moveTo(mx - 4.6, my - 0.8)
            m.quadTo(mx, my + 4.4, mx + 4.6, my - 0.8)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(c, 1.9, Qt.SolidLine, Qt.RoundCap))
            p.drawPath(m)
            return

        if self.state == MascotState.THINKING:
            p.setPen(Qt.NoPen)
            c.setAlpha(185)
            p.setBrush(c)
            p.drawEllipse(QPointF(mx + 1.8, my + 0.4), 1.7, 1.5)
            return

        if self.state == MascotState.NEEDS_APPROVAL:
            c.setAlpha(220)
            p.setPen(QPen(c, 1.6))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(QPointF(mx, my + 0.3), 2.5, 2.2)
            return

        if self.state == MascotState.ERROR:
            m = QPainterPath()
            m.moveTo(mx - 3.6, my + 1.8)
            m.quadTo(mx, my - 1.4, mx + 3.6, my + 1.8)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor("#fca5a5"), 1.6, Qt.SolidLine, Qt.RoundCap))
            p.drawPath(m)
            return

        if self.state == MascotState.SLEEPING:
            c.setAlpha(110)
            p.setPen(Qt.NoPen)
            p.setBrush(c)
            r = 1.4 + 0.35 * math.sin(self._t * 1.4)
            p.drawEllipse(QPointF(mx, my + 0.6), r, r * 0.85)
            return

        # Subtle friendly minimal curve in IDLE / WORKING
        c.setAlpha(155 if self.hovered else 95)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(c, 1.45, Qt.SolidLine, Qt.RoundCap))
        m = QPainterPath()
        m.moveTo(mx - 3.2, my - 0.1)
        m.quadTo(mx, my + (2.3 if self.hovered else 1.5), mx + 3.2, my - 0.1)
        p.drawPath(m)

    def _draw_overlays(self, p: QPainter, cx: float, cy: float):
        if self.state == MascotState.THINKING:
            # 3 sleek orbiting pearl dots above head
            for k in range(3):
                ang = self._t * 2.8 + k * (2.0 * math.pi / 3.0)
                dx = cx + math.cos(ang) * 20.0
                dy = (cy - 49.5) + math.sin(ang) * 4.2
                depth = 0.6 + 0.4 * (0.5 + 0.5 * math.sin(ang))
                c = QColor(self.theme.eye_core)
                c.setAlpha(int(110 + 145 * depth))
                p.setPen(Qt.NoPen)
                p.setBrush(c)
                p.drawEllipse(QPointF(dx, dy), 2.5 * depth, 2.5 * depth)
            return

        if self.state == MascotState.WORKING:
            # Floating glass tool badge at top-right with rotating progress ring
            glyph, _, hex_c = TOOL_BADGES.get(self.active_tool, ("M", "Moodle", "#f59e0b"))
            bx, by = cx + 28.0, cy - 26.0 + math.sin(self._t * 3.2) * 1.8
            r = 11.0
            p.setPen(QPen(QColor(255, 255, 255, 42), 1.0))
            p.setBrush(QColor(12, 13, 18, 238))
            p.drawEllipse(QPointF(bx, by), r, r)
            # Animated accent arc
            arc_pen = QPen(QColor(hex_c), 2.0, Qt.SolidLine, Qt.RoundCap)
            p.setPen(arc_pen)
            p.setBrush(Qt.NoBrush)
            start_deg = int((-self._t * 210.0) * 16)
            p.drawArc(QRectF(bx - r + 1.2, by - r + 1.2, (r - 1.2) * 2, (r - 1.2) * 2), start_deg, 115 * 16)
            # Crisp glyph letter
            p.setPen(QColor("#f5f5f7"))
            f = QFont("Segoe UI", 8)
            f.setBold(True)
            p.setFont(f)
            p.drawText(QRectF(bx - r, by - r, r * 2, r * 2), Qt.AlignCenter, glyph)
            return

        if self.state == MascotState.NEEDS_APPROVAL:
            # Bouncing crisp notification badge '!'
            bx = cx + 26.0
            by = cy - 27.0 - abs(math.sin(self._t * 4.5)) * 3.5
            r = 9.5
            p.setPen(QPen(QColor(255, 255, 255, 200), 1.2))
            p.setBrush(QColor("#0ea5e9"))
            p.drawEllipse(QPointF(bx, by), r, r)
            p.setPen(QColor("#ffffff"))
            f = QFont("Segoe UI", 9)
            f.setBold(True)
            p.setFont(f)
            p.drawText(QRectF(bx - r, by - r, r * 2, r * 2), Qt.AlignCenter, "!")
            return

        if self.state == MascotState.HAPPY:
            # Twinkling 4-point sparkle stars around shoulders
            stars = ((-33.0, -24.0, 0.0, 5.0), (34.0, -21.0, 1.3, 4.4), (27.0, 20.0, 2.5, 3.6))
            for ox, oy, ph, sz in stars:
                tw = 0.45 + 0.55 * (0.5 + 0.5 * math.sin(self._t * 7.0 + ph))
                self._draw_sparkle(p, cx + ox, cy + oy - math.sin(self._t * 3.0 + ph) * 2.0, sz * tw, QColor("#fef08a"))
            return

        if self.state == MascotState.SLEEPING:
            # Drifting sleepy 'z' characters floating gently upward
            for k in range(3):
                prog = (self._t * 0.36 + k * 0.33) % 1.0
                zx = cx + 18.0 + prog * 18.0 + math.sin(prog * 6.0 + k) * 3.0
                zy = cy - 22.0 - prog * 28.0
                alpha = int(math.sin(prog * math.pi) * 200)
                f = QFont("Segoe UI", int(round(6.5 + prog * 4.5)))
                f.setBold(True)
                p.setFont(f)
                p.setPen(QColor(226, 232, 240, alpha))
                p.drawText(QPointF(zx, zy), "z")

    @staticmethod
    def _draw_sparkle(p: QPainter, x: float, y: float, r_out: float, color: QColor):
        r_in = r_out * 0.28
        sp = QPainterPath()
        for i in range(8):
            ang = i * (math.pi / 4.0) - math.pi / 2.0
            r = r_out if i % 2 == 0 else r_in
            px, py = x + math.cos(ang) * r, y + math.sin(ang) * r
            if i == 0:
                sp.moveTo(px, py)
            else:
                sp.lineTo(px, py)
        sp.closeSubpath()
        p.setPen(Qt.NoPen)
        p.setBrush(color)
        p.drawPath(sp)
