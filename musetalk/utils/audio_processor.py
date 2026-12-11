import math
import os

import librosa
import numpy as np
import torch
from einops import rearrange
from transformers import AutoFeatureExtractor
from musetalk.utils.frame_clock import frame_rate, frame_count, feature_index


class AudioProcessor:
    def __init__(self, feature_extractor_path="openai/whisper-tiny/"):
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(feature_extractor_path)

    def get_audio_feature(self, wav_path, start_index=0, weight_dtype=None):
        if not os.path.exists(wav_path):
            raise FileNotFoundError(wav_path)
        librosa_output, sampling_rate = librosa.load(wav_path, sr=16000)
        assert sampling_rate == 16000
        # Split audio into 30s segments
        segment_length = 30 * sampling_rate
        segments = [librosa_output[i:i + segment_length] for i in range(0, len(librosa_output), segment_length)]

        features = []
        for segment in segments:
            audio_feature = self.feature_extractor(
                segment,
                return_tensors="pt",
                sampling_rate=sampling_rate
            ).input_features
            if weight_dtype is not None:
                audio_feature = audio_feature.to(dtype=weight_dtype)
            features.append(audio_feature)

        return features, len(librosa_output)

    def get_whisper_chunk(
        self,
        whisper_input_features,
        device,
        weight_dtype,
        whisper,
        librosa_length,
        fps=25,
        audio_padding_length_left=2,
        audio_padding_length_right=2,
    ):
        fps = frame_rate(fps)
        if not whisper_input_features or librosa_length <= 0:
            raise ValueError("Audio has no usable samples")
        audio_feature_length_per_frame = 2 * (audio_padding_length_left + audio_padding_length_right + 1)
        whisper_feature = []
        # Process multiple 30s mel input features
        for input_feature in whisper_input_features:
            input_feature = input_feature.to(device).to(weight_dtype)
            audio_feats = whisper.encoder(input_feature, output_hidden_states=True).hidden_states
            audio_feats = torch.stack(audio_feats, dim=2)
            whisper_feature.append(audio_feats)

        whisper_feature = torch.cat(whisper_feature, dim=1)
        # Trim the last segment to remove padding
        sr = 16000
        audio_fps = 50
        whisper_idx_multiplier = audio_fps / fps
        num_frames = frame_count(librosa_length, sr, fps)
        if not num_frames:
            raise ValueError("Audio is shorter than one output frame")
        actual_length = librosa_length * audio_fps // sr
        whisper_feature = whisper_feature[:,:actual_length,...]

        # Keep historical left context; allocate the right pad explicitly so
        # even a short clip has a complete feature window at its final frame.
        pad_left = math.ceil(whisper_idx_multiplier) * audio_padding_length_left
        last_index = feature_index(num_frames - 1, audio_fps, fps)
        pad_right = max(0, last_index + audio_feature_length_per_frame
                        - pad_left - whisper_feature.shape[1])
        shape = list(whisper_feature.shape)
        whisper_feature = torch.cat([
            whisper_feature.new_zeros((shape[0], pad_left, *shape[2:])),
            whisper_feature,
            whisper_feature.new_zeros((shape[0], pad_right, *shape[2:])),
        ], 1)
        audio_prompts = []
        for frame_index in range(num_frames):
            audio_index = feature_index(frame_index, audio_fps, fps)
            audio_clip = whisper_feature[:, audio_index:audio_index + audio_feature_length_per_frame]
            if audio_clip.shape[1] != audio_feature_length_per_frame:
                raise RuntimeError(f"Incomplete audio feature window at frame {frame_index}")
            audio_prompts.append(audio_clip)

        audio_prompts = torch.cat(audio_prompts, dim=0)  # T, 10, 5, 384
        audio_prompts = rearrange(audio_prompts, 'b c h w -> b (c h) w')
        return audio_prompts

if __name__ == "__main__":
    audio_processor = AudioProcessor()
    wav_path = "./2.wav"
    audio_feature, librosa_feature_length = audio_processor.get_audio_feature(wav_path)
    print("Audio Feature shape:", audio_feature.shape)
    print("librosa_feature_length:", librosa_feature_length)

