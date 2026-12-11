import argparse
from pathlib import Path
from tempfile import mkdtemp, TemporaryDirectory
import os
from omegaconf import OmegaConf
import numpy as np
import cv2
import torch
import glob
import pickle
import sys
from tqdm import tqdm
import json
from transformers import WhisperModel

from musetalk.utils.face_parsing import FaceParsing
from musetalk.utils.frame_timeline import iter_indexed_results, source_box
from musetalk.utils.preprocessing import get_landmark_and_bbox, read_imgs
from musetalk.utils.blending import get_image_prepare_material, get_image_blending
from musetalk.utils.utils import load_all_model
from musetalk.utils.audio_processor import AudioProcessor
from musetalk.utils.media_export import export_frames
from musetalk.utils.frame_clock import frame_rate

import shutil
import time
import subprocess


def fast_check_ffmpeg():
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        return True
    except:
        return False


def video2imgs(vid_path, save_path, ext='.png', cut_frame=10000000):
    cap = cv2.VideoCapture(vid_path)
    try:
        if not cap.isOpened():
            raise OSError(f"Could not open avatar video: {vid_path}")
        for count in range(cut_frame + 1):
            ret, frame = cap.read()
            if not ret:
                break
            if not cv2.imwrite(f"{save_path}/{count:08d}{ext}", frame):
                raise OSError(f"Could not stage avatar source frame {count}")
    finally:
        cap.release()


def osmakedirs(path_list):
    for path in path_list:
        os.makedirs(path) if not os.path.exists(path) else None


class Avatar:
    def __init__(self, avatar_id, video_path, bbox_shift, batch_size, preparation):
        self.avatar_id = avatar_id
        self.video_path = video_path
        self.bbox_shift = bbox_shift
        # 根据版本设置不同的基础路径
        if args.version == "v15":
            self.base_path = f"./results/{args.version}/avatars/{avatar_id}"
        else:  # v1
            self.base_path = f"./results/avatars/{avatar_id}"
            
        self.avatar_path = f"{self.base_path}.timeline-v1"  # Preserve the legacy cache
        self.full_imgs_path = f"{self.avatar_path}/full_imgs"
        self.coords_path = f"{self.avatar_path}/coords.pkl"
        self.latents_out_path = f"{self.avatar_path}/latents.pt"
        self.video_out_path = f"{self.avatar_path}/vid_output/"
        self.mask_out_path = f"{self.avatar_path}/mask"
        self.mask_coords_path = f"{self.avatar_path}/mask_coords.pkl"
        self.avatar_info_path = f"{self.avatar_path}/avator_info.json"
        self.avatar_info = {
            "avatar_id": avatar_id,
            "video_path": video_path,
            "bbox_shift": bbox_shift,
            "version": args.version
        }
        self.preparation = preparation
        self.batch_size = batch_size
        self.init()
        self.validate_timeline_material()

    def init(self):
        if self.preparation:
            if os.path.exists(self.avatar_path):
                response = input(f"{self.avatar_id} exists, Do you want to re-create it ? (y/n)")
                if response.lower() == "y":
                    shutil.rmtree(self.avatar_path)
                    print("*********************************")
                    print(f"  creating avator: {self.avatar_id}")
                    print("*********************************")
                    osmakedirs([self.avatar_path, self.full_imgs_path, self.video_out_path, self.mask_out_path])
                    self.prepare_material()
                else:
                    self.input_latent_list_cycle = torch.load(self.latents_out_path)
                    with open(self.coords_path, 'rb') as f:
                        self.coord_list_cycle = pickle.load(f)
                    input_img_list = glob.glob(os.path.join(self.full_imgs_path, '*.[jpJP][pnPN]*[gG]'))
                    input_img_list = sorted(input_img_list, key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
                    self.frame_list_cycle = read_imgs(input_img_list)
                    with open(self.mask_coords_path, 'rb') as f:
                        self.mask_coords_list_cycle = pickle.load(f)
                    input_mask_list = glob.glob(os.path.join(self.mask_out_path, '*.[jpJP][pnPN]*[gG]'))
                    input_mask_list = sorted(input_mask_list, key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
                    self.mask_list_cycle = read_imgs(input_mask_list)
            else:
                print("*********************************")
                print(f"  creating avator: {self.avatar_id}")
                print("*********************************")
                osmakedirs([self.avatar_path, self.full_imgs_path, self.video_out_path, self.mask_out_path])
                self.prepare_material()
        else:
            if not os.path.exists(self.avatar_path):
                raise FileNotFoundError(f"{self.avatar_path} does not exist; prepare its timeline cache")

            with open(self.avatar_info_path, "r") as f:
                avatar_info = json.load(f)

            if avatar_info['bbox_shift'] != self.avatar_info['bbox_shift']:
                response = input(f" 【bbox_shift】 is changed, you need to re-create it ! (c/continue)")
                if response.lower() == "c":
                    shutil.rmtree(self.avatar_path)
                    print("*********************************")
                    print(f"  creating avator: {self.avatar_id}")
                    print("*********************************")
                    osmakedirs([self.avatar_path, self.full_imgs_path, self.video_out_path, self.mask_out_path])
                    self.prepare_material()
                else:
                    sys.exit()
            else:
                self.input_latent_list_cycle = torch.load(self.latents_out_path)
                with open(self.coords_path, 'rb') as f:
                    self.coord_list_cycle = pickle.load(f)
                input_img_list = glob.glob(os.path.join(self.full_imgs_path, '*.[jpJP][pnPN]*[gG]'))
                input_img_list = sorted(input_img_list, key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
                self.frame_list_cycle = read_imgs(input_img_list)
                with open(self.mask_coords_path, 'rb') as f:
                    self.mask_coords_list_cycle = pickle.load(f)
                input_mask_list = glob.glob(os.path.join(self.mask_out_path, '*.[jpJP][pnPN]*[gG]'))
                input_mask_list = sorted(input_mask_list, key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
                self.mask_list_cycle = read_imgs(input_mask_list)

    @torch.no_grad()
    def prepare_material(self):
        print("preparing data materials ... ...")
        with open(self.avatar_info_path, "w") as f:
            json.dump(self.avatar_info, f)

        print("extracting landmarks...")
        with TemporaryDirectory(prefix="source-", dir=self.avatar_path) as staged_source:
            source_dir = self.video_path
            if os.path.isfile(self.video_path):
                video2imgs(self.video_path, staged_source)
                source_dir = staged_source
            input_img_list = sorted(glob.glob(os.path.join(source_dir, '*.[jpJP][pnPN]*[gG]')))
            coord_list, frame_list = get_landmark_and_bbox(input_img_list, self.bbox_shift)
        if not frame_list or len(frame_list) != len(coord_list):
            raise ValueError("Source frames and face boxes must be nonempty and aligned")
        input_latent_list, boxes = [], []
        margin = args.extra_margin if args.version == "v15" else 0
        for bbox, frame in zip(coord_list, frame_list):
            box = source_box(frame, bbox, margin)
            boxes.append(box)
            if box is None:
                input_latent_list.append(None)
                continue
            x1, y1, x2, y2 = box
            crop = cv2.resize(frame[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_LANCZOS4)
            input_latent_list.append(vae.get_latents_for_unet(crop))

        self.frame_list_cycle = frame_list + frame_list[::-1]
        self.coord_list_cycle = boxes + boxes[::-1]
        self.input_latent_list_cycle = input_latent_list + input_latent_list[::-1]
        self.mask_coords_list_cycle = []
        self.mask_list_cycle = []

        for i, frame in enumerate(tqdm(self.frame_list_cycle)):
            if not cv2.imwrite(f"{self.full_imgs_path}/{i:08d}.png", frame):
                raise OSError(f"Could not write avatar source frame {i}")
            box = self.coord_list_cycle[i]
            if box is None:
                # Keep a placeholder on disk; never use it in the compositor.
                mask, crop_box = np.zeros((1, 1), dtype=np.uint8), None
            else:
                mode = args.parsing_mode if args.version == "v15" else "raw"
                mask, crop_box = get_image_prepare_material(frame, box, fp=fp, mode=mode)
            if not cv2.imwrite(f"{self.mask_out_path}/{i:08d}.png", mask):
                raise OSError(f"Could not write avatar mask {i}")
            self.mask_coords_list_cycle.append(crop_box)
            self.mask_list_cycle.append(mask)

        with open(self.mask_coords_path, 'wb') as f:
            pickle.dump(self.mask_coords_list_cycle, f)

        with open(self.coords_path, 'wb') as f:
            pickle.dump(self.coord_list_cycle, f)

        torch.save(self.input_latent_list_cycle, os.path.join(self.latents_out_path))

    def validate_timeline_material(self):
        total = len(self.frame_list_cycle)
        streams = (self.coord_list_cycle, self.input_latent_list_cycle,
                   self.mask_list_cycle, self.mask_coords_list_cycle)
        if not total or total % 2 or any(len(stream) != total for stream in streams):
            raise ValueError("Invalid avatar timeline cache; prepare a fresh versioned cache")
        for i, (box, latent, mask, mask_box) in enumerate(zip(*streams)):
            if self.frame_list_cycle[i] is None or (box is None) != (latent is None):
                raise ValueError(f"Invalid avatar frame/latent cache slot {i}")
            if box is not None and (mask is None or mask_box is None):
                raise ValueError(f"Invalid avatar mask cache slot {i}")

    def composite_output(self, slot, prediction):
        i = slot.cycle_index
        frame = self.frame_list_cycle[i].copy()
        if prediction is None:
            print(f"Warning: missed face at output {slot.output_index}, source {slot.source_index}; using source frame")
            return frame
        box = self.coord_list_cycle[i]
        x1, y1, x2, y2 = box
        patch = cv2.resize(prediction.astype(np.uint8), (x2 - x1, y2 - y1))
        return get_image_blending(frame, patch, box, self.mask_list_cycle[i],
                                  self.mask_coords_list_cycle[i])

    @torch.no_grad()
    def inference(self, audio_path, out_vid_name, fps, skip_save_images):
        fps = frame_rate(fps)
        output_vid = (Path(self.video_out_path) / (out_vid_name + ".mp4")
                      if out_vid_name is not None and not skip_save_images else None)
        output_parent = output_vid.parent if output_vid is not None else Path(self.avatar_path)
        output_parent.mkdir(parents=True, exist_ok=True)
        task_dir = Path(mkdtemp(prefix=".musetalk-", dir=output_parent))
        self._render_dir = task_dir / "rendered"
        self._render_dir.mkdir()
        print(f"Realtime diagnostics directory: {task_dir}")
        print("start inference")
        ############################################## extract audio feature ##############################################
        start_time = time.time()
        # Extract audio features
        whisper_input_features, librosa_length = audio_processor.get_audio_feature(audio_path, weight_dtype=weight_dtype)
        whisper_chunks = audio_processor.get_whisper_chunk(
            whisper_input_features,
            device,
            weight_dtype,
            whisper,
            librosa_length,
            fps=fps,
            audio_padding_length_left=args.audio_padding_length_left,
            audio_padding_length_right=args.audio_padding_length_right,
        )
        print(f"processing audio:{audio_path} costs {(time.time() - start_time) * 1000}ms")
        ############################################## inference batch by batch ##############################################
        video_num = len(whisper_chunks)
        start_time = time.time()

        def infer_batch(audio, latents):
            audio_features = pe(torch.stack(audio).to(device))
            latent_batch = torch.cat(latents).to(device=device, dtype=unet.model.dtype)
            pred = unet.model(latent_batch, timesteps, encoder_hidden_states=audio_features).sample
            return vae.decode_latents(pred.to(device=device, dtype=vae.vae.dtype))

        # Serial per-batch compositing removes the deadlock-prone worker.
        # Benchmark before promoting this to the realtime default.
        results = iter_indexed_results(whisper_chunks, self.input_latent_list_cycle,
                                       self.batch_size, infer_batch)
        for slot, prediction in tqdm(results, total=video_num):
            frame = self.composite_output(slot, prediction)
            if not skip_save_images:
                path = str(self._render_dir / f"{slot.output_index:08d}.png")
                if not cv2.imwrite(path, frame):
                    raise OSError(f"Could not write realtime frame {slot.output_index}")

        if skip_save_images:
            print('Total process time of {} frames without saving images = {}s'.format(
                video_num,
                time.time() - start_time))
        else:
            print('Total process time of {} frames including saving images = {}s'.format(
                video_num,
                time.time() - start_time))

        if output_vid is not None:
            export_frames(self._render_dir, video_num, audio_path, fps, output_vid, task_dir)
            shutil.rmtree(task_dir)
            print(f"result is save to {output_vid}")
        elif skip_save_images:
            shutil.rmtree(task_dir)
        print("\n")


if __name__ == "__main__":
    '''
    This script is used to simulate online chatting and applies necessary pre-processing such as face detection and face parsing in advance. During online chatting, only UNet and the VAE decoder are involved, which makes MuseTalk real-time.
    '''

    parser = argparse.ArgumentParser()
    parser.add_argument("--version", type=str, default="v15", choices=["v1", "v15"], help="Version of MuseTalk: v1 or v15")
    parser.add_argument("--ffmpeg_path", type=str, default="./ffmpeg-4.4-amd64-static/", help="Path to ffmpeg executable")
    parser.add_argument("--gpu_id", type=int, default=0, help="GPU ID to use")
    parser.add_argument("--vae_type", type=str, default="sd-vae", help="Type of VAE model")
    parser.add_argument("--unet_config", type=str, default="./models/musetalk/musetalk.json", help="Path to UNet configuration file")
    parser.add_argument("--unet_model_path", type=str, default="./models/musetalk/pytorch_model.bin", help="Path to UNet model weights")
    parser.add_argument("--whisper_dir", type=str, default="./models/whisper", help="Directory containing Whisper model")
    parser.add_argument("--inference_config", type=str, default="configs/inference/realtime.yaml")
    parser.add_argument("--bbox_shift", type=int, default=0, help="Bounding box shift value")
    parser.add_argument("--result_dir", default='./results', help="Directory for output results")
    parser.add_argument("--extra_margin", type=int, default=10, help="Extra margin for face cropping")
    parser.add_argument("--fps", type=frame_rate, default=25, help="Video frames per second")
    parser.add_argument("--audio_padding_length_left", type=int, default=2, help="Left padding length for audio")
    parser.add_argument("--audio_padding_length_right", type=int, default=2, help="Right padding length for audio")
    parser.add_argument("--batch_size", type=int, default=20, help="Batch size for inference")
    parser.add_argument("--output_vid_name", type=str, default=None, help="Name of output video file")
    parser.add_argument("--use_saved_coord", action="store_true", help='Use saved coordinates to save time')
    parser.add_argument("--saved_coord", action="store_true", help='Save coordinates for future use')
    parser.add_argument("--parsing_mode", default='jaw', help="Face blending parsing mode")
    parser.add_argument("--left_cheek_width", type=int, default=90, help="Width of left cheek region")
    parser.add_argument("--right_cheek_width", type=int, default=90, help="Width of right cheek region")
    parser.add_argument("--skip_save_images",
                       action="store_true",
                       help="Whether skip saving images for better generation speed calculation",
                       )

    args = parser.parse_args()

    # Configure ffmpeg path
    if not fast_check_ffmpeg():
        print("Adding ffmpeg to PATH")
        # Choose path separator based on operating system
        path_separator = ';' if sys.platform == 'win32' else ':'
        os.environ["PATH"] = f"{args.ffmpeg_path}{path_separator}{os.environ['PATH']}"
        if not fast_check_ffmpeg():
            print("Warning: Unable to find ffmpeg, please ensure ffmpeg is properly installed")

    # Set computing device
    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")

    # Load model weights
    vae, unet, pe = load_all_model(
        unet_model_path=args.unet_model_path,
        vae_type=args.vae_type,
        unet_config=args.unet_config,
        device=device
    )
    timesteps = torch.tensor([0], device=device)

    pe = pe.half().to(device)
    vae.vae = vae.vae.half().to(device)
    unet.model = unet.model.half().to(device)

    # Initialize audio processor and Whisper model
    audio_processor = AudioProcessor(feature_extractor_path=args.whisper_dir)
    weight_dtype = unet.model.dtype
    whisper = WhisperModel.from_pretrained(args.whisper_dir)
    whisper = whisper.to(device=device, dtype=weight_dtype).eval()
    whisper.requires_grad_(False)

    # Initialize face parser with configurable parameters based on version
    if args.version == "v15":
        fp = FaceParsing(
            left_cheek_width=args.left_cheek_width,
            right_cheek_width=args.right_cheek_width
        )
    else:  # v1
        fp = FaceParsing()

    inference_config = OmegaConf.load(args.inference_config)
    print(inference_config)

    for avatar_id in inference_config:
        data_preparation = inference_config[avatar_id]["preparation"]
        video_path = inference_config[avatar_id]["video_path"]
        if args.version == "v15":
            bbox_shift = 0
        else:
            bbox_shift = inference_config[avatar_id]["bbox_shift"]
        avatar = Avatar(
            avatar_id=avatar_id,
            video_path=video_path,
            bbox_shift=bbox_shift,
            batch_size=args.batch_size,
            preparation=data_preparation)

        audio_clips = inference_config[avatar_id]["audio_clips"]
        for audio_num, audio_path in audio_clips.items():
            print("Inferring using:", audio_path)
            avatar.inference(audio_path,
                           audio_num,
                           args.fps,
                           args.skip_save_images)
