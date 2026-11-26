// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brady Balk
/**
 * Watch a kept clip without leaving Export: the render as it will post,
 * with the Cutting Room one button (or E) away. Arrows step through the
 * clips the page was showing when it opened.
 *
 * Lives outside Export's ViewPanel (StudioApp mounts it beside the share
 * dialog), because a hidden panel keeps its last draw and a video in it
 * would keep playing behind another page.
 */
import { useEffect, useRef, type KeyboardEvent, type RefObject } from "react";
import { fmtClock } from "../lib/format";
import { Check, ChevronLeft, ChevronRight, Scissors, X } from "../lib/icons";
import { durationOf } from "../lib/reviewDeck";
import { sessionDate } from "../ui/SessionCard";
import type { ExportItem } from "./ExportView";

export interface ClipPlayerState { items: ExportItem[]; index: number }

export function ClipPlayerDialog({
  player,
  selectedIds,
  dialogRef,
  onIndex,
  onEdit,
  onToggleSelect,
  onClose,
}: {
  player: ClipPlayerState | null;
  selectedIds: Set<string>;
  dialogRef: RefObject<HTMLDivElement | null>;
  onIndex: (index: number) => void;
  onEdit: (item: ExportItem) => void;
  onToggleSelect: (clipId: string) => void;
  onClose: () => void;
}) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const item = player ? player.items[player.index] : undefined;
  const clip = item?.clip;
  const count = player?.items.length ?? 0;
  const index = player?.index ?? 0;

  // A clip with no render yet plays its window of the source recording.
  const windowStart = clip?.sourceWindow ? clip.start_time ?? 0 : 0;
  const windowEnd = clip?.sourceWindow ? clip.end_time ?? windowStart + (clip.duration || 0) : Infinity;

  useEffect(() => {
    if (!clip) videoRef.current?.pause();
  }, [clip]);

  const step = (delta: number) => {
    if (!count) return;
    const next = index + delta;
    if (next >= 0 && next < count) onIndex(next);
  };

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    // The video's own controls seek on arrows while it has focus.
    const onVideo = event.target instanceof HTMLVideoElement;
    if (event.key === "ArrowLeft" && !onVideo) { event.preventDefault(); step(-1); }
    else if (event.key === "ArrowRight" && !onVideo) { event.preventDefault(); step(1); }
    else if ((event.key === "e" || event.key === "E") && item) { event.preventDefault(); onEdit(item); }
  };

  const selected = clip ? selectedIds.has(clip.id) : false;
  const title = clip ? clip.hookLine || clip.title : "";

  return (
    <div
      className={`project-modal clip-player-modal ${item ? "open" : ""}`}
      onMouseDown={(event) => { if (event.target === event.currentTarget) onClose(); }}
    >
      <div
        ref={dialogRef}
        className="project-dialog clip-player"
        role="dialog"
        aria-modal="true"
        aria-labelledby="clip-player-title"
        tabIndex={-1}
        onKeyDown={onKeyDown}
      >
        {item && clip && (
          <>
            <div className="cp-frame">
              {clip.videoUrl ? (
                <video
                  key={`${clip.id}:${clip.videoUrl}`}
                  ref={videoRef}
                  src={clip.videoUrl}
                  poster={clip.thumbUrl}
                  controls
                  autoPlay
                  loop={!clip.sourceWindow}
                  playsInline
                  preload="auto"
                  aria-label={`${title}, playing`}
                  onLoadedMetadata={(event) => { if (clip.sourceWindow) event.currentTarget.currentTime = windowStart; }}
                  onTimeUpdate={(event) => {
                    const video = event.currentTarget;
                    if (clip.sourceWindow && video.currentTime >= windowEnd - 0.04) video.currentTime = windowStart;
                  }}
                />
              ) : (
                <p className="cp-empty t3">This clip has no render to play yet. Open it in the Cutting Room to build one.</p>
              )}
            </div>

            <div className="cp-side">
              <div className="cp-head">
                <h2 id="clip-player-title" className="disp">{title}</h2>
              </div>
              <p className="cp-meta t3">
                {item.session.name}
                <span className="num"> · {sessionDate(item.session)} · {fmtClock(durationOf(clip))}</span>
              </p>

              <div className="cp-actions">
                <button type="button" className="btn heat" data-autofocus onClick={() => onEdit(item)}>
                  <Scissors aria-hidden="true" />Edit in Cutting Room<kbd>E</kbd>
                </button>
                <button type="button" className="btn" aria-pressed={selected} onClick={() => onToggleSelect(clip.id)}>
                  {selected ? <><Check aria-hidden="true" />Picked for export</> : "Pick for export"}
                </button>
              </div>

              {count > 1 && (
                <div className="cp-nav" role="group" aria-label="Other clips">
                  <button type="button" className="icon-btn" aria-label="Previous clip" disabled={index === 0} onClick={() => step(-1)}><ChevronLeft aria-hidden="true" /></button>
                  <span className="num t3">{index + 1} of {count}</span>
                  <button type="button" className="icon-btn" aria-label="Next clip" disabled={index >= count - 1} onClick={() => step(1)}><ChevronRight aria-hidden="true" /></button>
                </div>
              )}
            </div>
            <button type="button" className="icon-btn cp-close" aria-label="Close player" onClick={onClose}><X aria-hidden="true" /></button>
          </>
        )}
      </div>
    </div>
  );
}

export default ClipPlayerDialog;
