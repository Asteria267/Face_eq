# FaceEQ 
Again, hi ciggaa😛

Tilt your head left/right to scrub through a song.
Tilt up/down to change the pitch.
Keep your head still and it pauses.
No buttons. No keyboard. Just your face.

## How to run
pip install opencv-python mediapipe pygame numpy
python face_eq.py

## How it works
MediaPipe tracks your nose tip position every frame.
The further your nose moves from center, the faster it scrubs.
Dead zone in the middle prevents accidental triggers from natural head movement.

Built for Day 5 of Build Core'd Orcas 🐋
