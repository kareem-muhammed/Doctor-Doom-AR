CUSTOM AUDIO / THEME TRACK
==========================

If you have an audio file you want to play automatically during the experience
(for example, the Doctor Doom / Doomsday theme track), save it in this folder as:

    assets/audio/doom_theme.mp3

Supported filenames (checked in order):
  1. assets/audio/doom_theme.mp3   (requires miniaudio, installed in .venv)
  2. assets/audio/doom_theme.wav   (always supported, zero extra dependencies)
  3. assets/audio/doom_theme.ogg
  4. assets/audio/doom_theme.flac

If no custom doom_theme.* file is present, the app uses a built-in dark
cinematic ambient synth drone (doom_ambient.wav), paired with procedural
pyramid charge energy hum (doom_charge.wav) and bass-drop DOOM logo impact
SFX (doom_impact.wav).

Note: Copyrighted audio from Instagram Reels cannot be automatically scraped
or bundled; place your own licensed/personal audio file here and restart.
Press M at runtime to mute/unmute audio.
