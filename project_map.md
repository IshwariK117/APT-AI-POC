# APT frontend project map

## Structure

- Next.js App Router: routes are folders under `src/app`, each route entry is `page.tsx` (for example `/dashboard`, `/popup/confusion`, `/popup/unique-ids`). Shared shell/providers live in `src/app/layout.tsx` and `src/app/providers.tsx`.
- Reusable components are grouped by feature in `src/components/{dashboard,annotation,feedback,layout,ai-assistant,ui}`. Feature-specific code also exists in `src/features`.
- Import with `@/…`; aliases cover `components`, `features`, `hooks`, `lib`, `store`, `utils`, `schemas`, and `types`.
- API helpers are one function-oriented file each under `src/lib/api`. They use `NEXT_PUBLIC_SERVER_ENDPOINT` and `fetch`; React Query is used by consuming components.

## API helpers

Project and activity:

- `createProject(formData)` — upload/create a video project.
- `getProjectList(page, pageSize)` — paginated project list.
- `deleteProject(projectId)` — delete a project.
- `getActivityLogs(projectId)`, `addActivityLog(payload)`, `exportActivityLogs(projectId)` — activity log read/write/export.
- `exportTrk(projectId)` — export project tracking data.

Frames, objects, and timeline:

- `getFrameData(projectId, frameNumber)` — objects/data for one frame.
- `getFrameRangeData(projectId, startFrame, endFrame, signal?)` — object data over a frame range (compressed response handling).
- `getTimelineData(projectId, start, end, signal?)` — timeline data (compressed response handling).
- `getUniqueIdsData(projectId, startFrame?, endFrame?)` — unique/object IDs, optionally bounded by frames.
- `getObjectData(projectId, objectId, frameNumber)`, `getActiveObjectRange(...)` — object details and active range.
- `getTrajectoryTable` exports `getUniqueIds(projectId)` — full unique-ID/trajectory table.

Trajectory operations and suggestions:

- `getTrajectoryGaps(projectId, objectId, options)` — gaps in an object trajectory.
- `getTrajectoryLengths(projectId, options)` — trajectory lengths with ordering/filtering.
- `getTrajectoryClipSuggestions(projectId, options)` — suggested clips.
- `getTrajectoryLinkingSuggestions(projectId, payload)` — suggested trajectory links.
- `getValidTrajectoryOverlap(projectId, trajectoryRange)` — validates overlap using frame-range data.
- `interpolateTrajectory(projectId, payload)` — fill/interpolate trajectory points.
- `getNextBreak(projectId, options)` — locate the next break candidate.

Editing/linking:

- `linkObjects(projectId, ...)`, `bulkLinkObjects(projectId, objects)` — link trajectories/objects.
- `getBulkLinkCandidates(projectId, payload)` — candidates for bulk linking.
- `swapObjects(projectId, ...)` — swap object identities.
- `breakObjects(projectId, breakType, ...)` — break an object trajectory.
- `clipObject(projectId, payload)` — clip an object trajectory.
- `objectDelete(videoId, ...)`, `bulkDeleteObjects(projectId, objectIds)` — delete one/many objects.
- `undoAction(projectId)`, `redoAction(projectId)` — undo/redo edits.

Confusion review:

- `getConfusionTable(projectId, ...)` — confusion table data.
- `getConfusionStatus(projectId, ...)` — current confusion-processing status.
- `recalculateConfusion(projectId, ...)` — request recalculation.

## Representative API usage

`src/components/dashboard/DynamicVideo.tsx` is the main example: it imports helpers from `@/lib/api/...`, uses `useQuery` for reads (passing React Query's `signal` where supported), and `useMutation` for edits/exports. Invalidate or refresh related query keys after mutations. For smaller examples, `src/components/annotation/AnnotationLandingPage.tsx` uses `getProjectList` in `useQuery` and `deleteProject`/`exportTrk` in mutations; `CreateProjectModal.tsx` uses `createProject`.

## Generation guidance

For a new page, add `src/app/<route>/page.tsx`, compose existing feature/UI components, and import API helpers directly from their individual `@/lib/api/<file>` paths. Check the helper signature before calling it; do not recreate endpoint URLs in page code. Use React Query for server reads/mutations and follow nearby query keys/invalidation behavior.
