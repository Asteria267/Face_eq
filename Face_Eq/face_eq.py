"""
███████╗ █████╗  ██████╗███████╗███████╗ ██████╗
██╔════╝██╔══██╗██╔════╝██╔════╝██╔════╝██╔═══██╗
█████╗  ███████║██║     █████╗  █████╗  ██║   ██║
██╔══╝  ██╔══██║██║     ██╔══╝  ██╔══╝  ██║▄▄ ██║
██║     ██║  ██║╚██████╗███████╗███████╗╚██████╔╝
╚═╝     ╚═╝  ╚═╝ ╚═════╝╚══════╝╚══════╝ ╚══▀▀═╝

Day 5 - Build Core'd Orcas
Tilt head left/right = scrub song. Tilt up/down = change pitch.
"""

import cv2
import mediapipe as mp
import pygame
import numpy as np
import time

# ─────────────────────────────────────────────
#  MEDIAPIPE SETUP
# ─────────────────────────────────────────────

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6
)

# nose tip landmark index in mediapipe
NOSE_TIP = 1

# ─────────────────────────────────────────────
#  PYGAME / AUDIO SETUP
# ─────────────────────────────────────────────

pygame.mixer.init(frequency=44100)
pygame.mixer.music.load("rock.mp3")
pygame.mixer.music.play(-1)   # loop forever
pygame.mixer.music.pause()    # but start paused

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────

DEAD_ZONE       = 0.08   # ignore offsets smaller than this
SCRUB_SPEED     = 2.0    # seconds to skip per frame when tilting
PITCH_MIN       = 0.5    # lowest pitch multiplier
PITCH_MAX       = 2.0    # highest pitch multiplier
SMOOTHING       = 0.15   # smoothing factor for nose position

# ─────────────────────────────────────────────
#  STATE
# ─────────────────────────────────────────────

nose_x_smooth = 0.5   # smoothed nose x position
nose_y_smooth = 0.5   # smoothed nose y position
current_pitch = 1.0   # normal pitch
is_playing    = False # is audio playing right now
song_position = 0.0   # current position in seconds
last_time     = time.time()

# ─────────────────────────────────────────────
#  DRAWING
# ─────────────────────────────────────────────

C_GREEN  = (0, 255, 120)
C_RED    = (60, 60, 255)
C_YELLOW = (0, 220, 255)
C_WHITE  = (240, 240, 240)
C_GRAY   = (100, 100, 110)
C_DARK   = (20, 20, 25)
C_ACCENT = (255, 180, 0)


def draw_hud(frame, nose_x, nose_y, offset_x, offset_y,
             pitch, playing, song_pos):
    h, w = frame.shape[:2]

    # ── top banner ──
    cv2.rectangle(frame, (0, 0), (w, 52), C_DARK, -1)

    status = "PLAYING" if playing else "PAUSED - move nose out of dead zone"
    color  = C_GREEN if playing else C_GRAY
    cv2.putText(frame, status, (16, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

    # ── pitch bar (right side) ──
    bar_h = h - 120
    bar_x = w - 60
    cv2.rectangle(frame, (bar_x, 60), (bar_x + 30, 60 + bar_h), C_DARK, -1)
    cv2.rectangle(frame, (bar_x, 60), (bar_x + 30, 60 + bar_h), C_GRAY, 1)

    pitch_ratio = (pitch - PITCH_MIN) / (PITCH_MAX - PITCH_MIN)
    fill_h = int(bar_h * pitch_ratio)
    fill_y = 60 + bar_h - fill_h
    cv2.rectangle(frame, (bar_x, fill_y),
                  (bar_x + 30, 60 + bar_h), C_ACCENT, -1)

    cv2.putText(frame, "PITCH", (bar_x - 10, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, C_ACCENT, 1)
    cv2.putText(frame, f"{pitch:.1f}x", (bar_x - 5, 60 + bar_h + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_ACCENT, 1)

    # ── nose position dot on minimap ──
    map_x = int(nose_x * 200) + 20
    map_y = int(nose_y * 150) + 70
    cv2.rectangle(frame, (20, 70), (220, 220), C_DARK, -1)
    cv2.rectangle(frame, (20, 70), (220, 220), C_GRAY, 1)

    # dead zone circle on minimap
    cv2.circle(frame, (120, 145), 20, C_YELLOW, 1)

    # nose dot
    cv2.circle(frame, (map_x, map_y), 8, C_GREEN, -1)
    cv2.putText(frame, "nose map", (20, 67),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, C_GRAY, 1)

    # ── offset indicators ──
    if abs(offset_x) > DEAD_ZONE:
        direction = ">> SCRUB FORWARD" if offset_x > 0 else "<< SCRUB BACK"
        color = C_GREEN if offset_x > 0 else C_RED
        cv2.putText(frame, direction, (20, h - 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

    if abs(offset_y) > DEAD_ZONE:
        direction = "PITCH UP" if offset_y < 0 else "PITCH DOWN"
        color = C_ACCENT
        cv2.putText(frame, direction, (20, h - 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

    # ── song position ──
    mins = int(song_pos) // 60
    secs = int(song_pos) % 60
    cv2.putText(frame, f"pos: {mins}:{secs:02d}",
                (20, h - 10), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, C_GRAY, 1)


# ─────────────────────────────────────────────
#  MAIN LOOP
# ─────────────────────────────────────────────

def main():
    global nose_x_smooth, nose_y_smooth, current_pitch
    global is_playing, song_position, last_time

    print("\n FaceEQ - Day 5")
    print("   Tilt head left/right = scrub. Tilt up/down = pitch.")
    print("   Keep head center to pause. Q to quit.\n")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Webcam not found. Try VideoCapture(1)")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame  = cv2.flip(frame, 1)
        h, w   = frame.shape[:2]
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        now    = time.time()
        dt     = now - last_time   # time since last frame
        last_time = now

        results = face_mesh.process(rgb)

        offset_x = offset_y = 0.0

        if results.multi_face_landmarks:
            lms   = results.multi_face_landmarks[0].landmark
            nose  = lms[NOSE_TIP]

            # smooth the nose position (less jittery)
            nose_x_smooth += SMOOTHING * (nose.x - nose_x_smooth)
            nose_y_smooth += SMOOTHING * (nose.y - nose_y_smooth)

            # how far from center?
            offset_x = nose_x_smooth - 0.5
            offset_y = nose_y_smooth - 0.5

            # ── SCRUBBING (left/right) ──
            if abs(offset_x) > DEAD_ZONE:
                # intensity = how far beyond dead zone
                intensity    = (abs(offset_x) - DEAD_ZONE) / (0.5 - DEAD_ZONE)
                direction    = 1 if offset_x > 0 else -1
                song_position += direction * intensity * SCRUB_SPEED * dt
                song_position  = max(0.0, song_position)

                pygame.mixer.music.set_pos(song_position)
                if not is_playing:
                    pygame.mixer.music.unpause()
                    is_playing = True

            # ── PITCH (up/down) ──
            if abs(offset_y) > DEAD_ZONE:
                intensity     = (abs(offset_y) - DEAD_ZONE) / (0.5 - DEAD_ZONE)
                # up = smaller y = higher pitch
                direction     = -1 if offset_y < 0 else 1
                current_pitch += direction * intensity * 0.02
                current_pitch  = np.clip(current_pitch, PITCH_MIN, PITCH_MAX)

            # ── DEAD ZONE = pause ──
            if abs(offset_x) <= DEAD_ZONE and abs(offset_y) <= DEAD_ZONE:
                if is_playing:
                    pygame.mixer.music.pause()
                    is_playing = False

        # update song position counter when playing
        if is_playing:
            song_position += dt

        draw_hud(frame, nose_x_smooth, nose_y_smooth,
                 offset_x, offset_y, current_pitch,
                 is_playing, song_position)

        cv2.imshow("FaceEQ", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()
    pygame.mixer.music.stop()
    print("\n FaceEQ closed.")


if __name__ == "__main__":
    main()
