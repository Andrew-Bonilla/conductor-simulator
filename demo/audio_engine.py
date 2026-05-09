import fluidsynth
import pretty_midi
import numpy as np
import threading
import time

class OrchestraEngine:
    def __init__(self, midi_path, soundfont_path):
        self.midi_path = midi_path
        self.soundfont_path = soundfont_path
        
        # Playback state
        self.tempo_scale = 1.0
        self.volume = 0.8
        self.playing = True
        self.current_time = 0.0
        
        # Load MIDI
        self.midi = pretty_midi.PrettyMIDI(midi_path)
        self.total_duration = self.midi.get_end_time()
        print(f"Loaded MIDI: {self.total_duration:.1f}s, {len(self.midi.instruments)} instruments")
        
        # Initialize FluidSynth with higher polyphony
        self.fs = fluidsynth.Synth(gain=0.5)
        self.fs.setting('synth.polyphony', 256)
        self.fs.setting('synth.cpu-cores', 4)
        self.fs.start(driver='coreaudio')
        self.sfid = self.fs.sfload(soundfont_path)
        self.fs.program_reset()
        
        # Set up each instrument channel
        for i, instrument in enumerate(self.midi.instruments):
            if i >= 16:
                break
            channel = 9 if instrument.is_drum else i
            self.fs.program_select(channel, self.sfid, 0, instrument.program)
        
        print("Audio engine initialized.")
        
        # Build note schedule
        self.notes = self._build_note_schedule()
        self.note_index = 0
        
        # Start playback thread
        self._thread = threading.Thread(target=self._playback_loop, daemon=True)
        self._thread.start()

    def _build_note_schedule(self):
        #Flatten all notes from all instruments into a sorted list.
        notes = []
        for i, instrument in enumerate(self.midi.instruments):
            if i >= 16:
                break
            channel = 9 if instrument.is_drum else i
            for note in instrument.notes:
                notes.append({
                    'start': note.start,
                    'end': note.end,
                    'pitch': note.pitch,
                    'velocity': note.velocity,
                    'channel': channel
                })
        notes.sort(key=lambda x: x['start'])
        return notes

    def _playback_loop(self):
        #tracks MIDI position incrementally
        last_wall = time.time()
        self.current_time = 0.0

        while self.playing:
            now = time.time()
            delta_wall = now - last_wall
            last_wall = now

            # Advance MIDI position by scaled wall time
            self.current_time += delta_wall * self.tempo_scale

            # Loop when we reach the end
            if self.current_time >= self.total_duration:
                self.current_time = 0.0
                self.note_index = 0
                self.fs.system_reset()
                for i, instrument in enumerate(self.midi.instruments):
                    if i >= 16:
                        break
                    channel = 9 if instrument.is_drum else i
                    self.fs.program_select(channel, self.sfid, 0, instrument.program)

            # Play any notes that should start now
            while (self.note_index < len(self.notes) and
                self.notes[self.note_index]['start'] <= self.current_time):
                note = self.notes[self.note_index]
                vel = int(note['velocity'] * self.volume)
                vel = max(1, min(127, vel))
                if self.playing:
                    self.fs.noteon(note['channel'], note['pitch'], vel)
                    duration = (note['end'] - note['start']) / self.tempo_scale
                    threading.Timer(
                        duration,
                        self._note_off,
                        args=[note['channel'], note['pitch']]
                    ).start()
                self.note_index += 1

            time.sleep(0.005)
            
    def _note_off(self, channel, pitch):
        if self.playing:
            self.fs.noteoff(channel, pitch)

    def set_tempo(self, scale):
        #Set tempo scale: 0.5=slow, 1.0=normal, 2.0=fast.
        self.tempo_scale = max(0.5, min(2.0, scale))

    def set_volume(self, vol):
        #Set volume: 0.0 to 1.0.
        self.volume = max(0.0, min(1.0, vol))

    def increase_tempo(self, amount=0.15):
        self.set_tempo(self.tempo_scale + amount)
        print(f"Tempo: {self.tempo_scale:.2f}x")

    def decrease_tempo(self, amount=0.15):
        self.set_tempo(self.tempo_scale - amount)
        print(f"Tempo: {self.tempo_scale:.2f}x")

    def increase_volume(self, amount=0.15):
        self.set_volume(self.volume + amount)
        print(f"Volume: {self.volume:.2f}")

    def decrease_volume(self, amount=0.15):
        self.set_volume(self.volume - amount)
        print(f"Volume: {self.volume:.2f}")

    def silence(self):
        #Immediately silence all notes.
        self.fs.system_reset()
        for i, instrument in enumerate(self.midi.instruments):
            if i >= 16:
                break
            channel = 9 if instrument.is_drum else i
            self.fs.program_select(channel, self.sfid, 0, instrument.program)
        print("Silence.")

    def stop(self):
        self.playing = False
        self.fs.system_reset()
        self.fs.delete()
        print("Audio engine stopped.")
