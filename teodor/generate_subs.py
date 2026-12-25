#!/usr/bin/env python3
import os
import sys
import argparse
import time
from faster_whisper import BatchedInferencePipeline

from teodor.defuse import (
    load_whisper_model,
    check_subtitle_sync,
    find_external_srt,
    VIDEO_EXTENSIONS,
    DEFAULT_MODEL,
)
from teodor.clean import (clean_segments, summarize, show_name_for,
                          DEFAULT_MODEL as CLEAN_MODEL)


def seconds_to_srt_time(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _split_text_proportional(text, seg_start, seg_end, max_chars_per_line=42, max_lines=2):
    """Split text into subtitle cards using proportional timestamps (no word data)."""
    import re
    tokens = re.split(r'(?<=[.!?,]) +', text.strip())
    chunks = []
    current = []
    current_len = 0
    max_chunk = max_chars_per_line * max_lines

    for token in tokens:
        space = 1 if current else 0
        if current_len + space + len(token) > max_chunk and current:
            chunks.append(' '.join(current))
            current = [token]
            current_len = len(token)
        else:
            current.append(token)
            current_len += space + len(token)
    if current:
        chunks.append(' '.join(current))

    if not chunks:
        return [(seg_start, seg_end, text.strip())]

    total_chars = sum(len(c) for c in chunks)
    duration = seg_end - seg_start
    result = []
    t = seg_start
    for chunk in chunks:
        ratio = len(chunk) / total_chars if total_chars else 1 / len(chunks)
        end = t + duration * ratio
        words_in_chunk = chunk.split()
        lines, line, line_len = [], [], 0
        for w in words_in_chunk:
            sp = 1 if line else 0
            if line_len + sp + len(w) > max_chars_per_line and line:
                lines.append(' '.join(line))
                line, line_len = [w], len(w)
            else:
                line.append(w)
                line_len += sp + len(w)
        if line:
            lines.append(' '.join(line))
        result.append((t, end, '\n'.join(lines)))
        t = end
    return result


def reflow_segments(segments, max_chars_per_line=42, max_lines=2):
    """Split segments into subtitle-sized chunks using word timestamps or proportional fallback."""
    result = []

    for seg in segments:
        seg_start, seg_end, text, words = seg

        if not words:
            # No word timestamps — split proportionally by text/punctuation
            result.extend(_split_text_proportional(text, seg_start, seg_end, max_chars_per_line, max_lines))
            continue

        # Group words into lines of max_chars_per_line chars
        lines = []
        line_words_list = []
        current_line = []
        current_words = []
        current_chars = 0

        for word in words:
            word_text = word.word.strip()
            if not word_text:
                continue
            space = 1 if current_line else 0
            if current_chars + space + len(word_text) > max_chars_per_line and current_line:
                lines.append(' '.join(current_line))
                line_words_list.append(current_words)
                current_line = [word_text]
                current_words = [word]
                current_chars = len(word_text)
            else:
                current_line.append(word_text)
                current_words.append(word)
                current_chars += space + len(word_text)

        if current_line:
            lines.append(' '.join(current_line))
            line_words_list.append(current_words)

        # Group lines into subtitle cards of max_lines lines each
        for i in range(0, len(lines), max_lines):
            chunk_lines = lines[i:i + max_lines]
            flat_words = [w for grp in line_words_list[i:i + max_lines] for w in grp]
            start = flat_words[0].start
            end = flat_words[-1].end
            result.append((start, end, '\n'.join(chunk_lines)))

    return result


def write_srt(segments, output_path):
    with open(output_path, 'w', encoding='utf-8') as f:
        for i, (start, end, text) in enumerate(segments, 1):
            f.write(f"{i}\n")
            f.write(f"{seconds_to_srt_time(start)} --> {seconds_to_srt_time(end)}\n")
            f.write(f"{text.strip()}\n\n")
    print(f"##########\nWrote {len(segments)} subtitle entries to: {output_path}\n##########")


def transcribe_to_segments(video_file, model_name=None, batch_size=6):
    model, device = load_whisper_model(model_name=model_name)

    transcribe_kwargs = dict(
        beam_size=5,
        word_timestamps=True,
        vad_filter=True,
        language="en",
    )

    print("##########\nTranscribing audio...\n##########")
    start_time = time.time()

    if batch_size > 0:
        batched = BatchedInferencePipeline(model=model)
        transcribe_kwargs['batch_size'] = batch_size
        print(f"##########\nUsing batched inference (batch_size={batch_size})\n##########")
        segments_iter, _ = batched.transcribe(video_file, **transcribe_kwargs)
    else:
        segments_iter, _ = model.transcribe(video_file, **transcribe_kwargs)

    segments = [(s.start, s.end, s.text, s.words) for s in segments_iter]
    elapsed = time.time() - start_time
    print(f"##########\nTranscription complete in {elapsed:.1f}s — {len(segments)} segments\n##########")
    return segments


def process_file(video_file, model_name, batch_size, sync_check,
                 clean=False, clean_model=None, clean_reasoning=None):
    base, _ = os.path.splitext(video_file)
    srt_out = base + ".srt"

    existing_srt = find_external_srt(video_file)

    if existing_srt:
        print(f"##########\nExisting SRT found: {existing_srt} — syncing...\n##########")
        if sync_check:
            check_subtitle_sync(video_file, existing_srt)
        else:
            print("##########\nSync check disabled (--no-sync-check)\n##########")
        return

    print(f"##########\nNo SRT found for: {os.path.basename(video_file)} — transcribing...\n##########")
    segments = transcribe_to_segments(video_file, model_name=model_name, batch_size=batch_size)

    if not segments:
        print(f"##########\nWarning: no segments produced for {video_file}\n##########")
        return

    segments = reflow_segments(segments)

    if clean:
        print("##########\nRunning LLM cleanup pass over the transcription...\n##########")
        segments, result = clean_segments(
            segments,
            log_path=base + ".clean-log.jsonl",
            model=clean_model or CLEAN_MODEL,
            reasoning=clean_reasoning,
            show=show_name_for(video_file),
        )
        print("##########\n" + summarize(result) + "\n##########")

    write_srt(segments, srt_out)


def main():
    parser = argparse.ArgumentParser(
        description='Generate or sync subtitle files for video files.'
    )
    parser.add_argument('-i', '--input', nargs='+', required=True,
                        help='Input video files or directories containing video files')
    parser.add_argument('--model', type=str, default=None,
                        help=f'Whisper model to use (default: {DEFAULT_MODEL})')
    parser.add_argument('--batch-size', type=int, default=6,
                        help='Batch size for GPU inference (0 to disable, default: 6)')
    parser.add_argument('--no-sync-check', action='store_true',
                        help='Skip ffsubsync sync verification for existing SRT files')
    parser.add_argument('--no-clean', action='store_true',
                        help='Skip the LLM cleanup pass (it runs by default)')
    parser.add_argument('--clean-model', type=str, default=None,
                        help=f'Model for the cleanup pass (default: {CLEAN_MODEL})')
    parser.add_argument('--clean-reasoning', type=str, default=None,
                        help='Reasoning effort for the cleanup pass '
                             '(default: the model\'s own default)')
    args = parser.parse_args()

    # Expand directories to video files
    video_files = []
    for item in args.input:
        item = os.path.abspath(item)
        if os.path.isdir(item):
            found = sorted(
                f for f in os.listdir(item)
                if os.path.splitext(f)[1].lower() in VIDEO_EXTENSIONS
                and '-CLEAN' not in f
            )
            if not found:
                print(f"##########\nNo video files found in directory: {item}\n##########")
            for f in found:
                video_files.append(os.path.join(item, f))
        else:
            video_files.append(item)

    sync_check = not args.no_sync_check

    for video_file in video_files:
        video_file = os.path.abspath(video_file)
        if not os.path.isfile(video_file):
            print(f"##########\nFile not found: {video_file}\n##########")
            continue
        process_file(video_file, args.model, args.batch_size, sync_check,
                     clean=not args.no_clean,
                     clean_model=args.clean_model,
                     clean_reasoning=args.clean_reasoning)
