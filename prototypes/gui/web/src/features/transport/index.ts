import type { Feature } from "../registry.js";
// Transport: the playback row and run timeline under the viewport.
import { isLive } from "../../state/app.js";
import { mountTransport } from "./panel.js";
import { COMPONENTS, hasFrames, canPlay, togglePlay, goEnd, nudgeSpeed, scaleBy } from "./actions.js";

const step = (app, delta) => () => app.step(delta);

function commands(app) {
  const g = "Playback";
  const list = [
    {
      id: "playback.toggle",
      title: "Play or pause",
      group: g,
      shortcut: "Space",
      enabled: canPlay,
      run: () => togglePlay(app),
    },
    {
      id: "playback.back",
      title: "Previous frame",
      group: g,
      shortcut: "ArrowLeft",
      enabled: hasFrames,
      run: step(app, -1),
    },
    {
      id: "playback.forward",
      title: "Next frame",
      group: g,
      shortcut: "ArrowRight",
      enabled: hasFrames,
      run: step(app, 1),
    },
    {
      id: "playback.back10",
      title: "Back 10 frames",
      group: g,
      shortcut: "Shift+ArrowLeft",
      enabled: hasFrames,
      run: step(app, -10),
    },
    {
      id: "playback.forward10",
      title: "Forward 10 frames",
      group: g,
      shortcut: "Shift+ArrowRight",
      enabled: hasFrames,
      run: step(app, 10),
    },
    {
      id: "playback.first",
      title: "First frame",
      group: g,
      shortcut: "Home",
      enabled: hasFrames,
      run: () => app.seekFrame(app.getState().run.firstFrame),
    },
    {
      id: "playback.last",
      title: "Last frame (follow while live)",
      group: g,
      shortcut: "End",
      enabled: hasFrames,
      run: () => goEnd(app),
    },
    {
      id: "playback.loop",
      title: "Loop playback on or off",
      group: g,
      shortcut: "L",
      run: () => app.setLoop(!app.getState().playback.loop),
    },
    {
      id: "playback.follow",
      title: "Follow the live run",
      group: g,
      enabled: isLive,
      run: () => app.followLive(),
    },
    { id: "playback.faster", title: "Play faster", group: g, run: () => nudgeSpeed(app, 1) },
    { id: "playback.slower", title: "Play slower", group: g, run: () => nudgeSpeed(app, -1) },
    { id: "playback.realtime", title: "Play at real time (1×)", group: g, run: () => app.setSpeed(1) },
    {
      id: "playback.reverse",
      title: "Reverse playback direction",
      group: g,
      run: () => app.setSpeed(-app.getState().playback.speed),
    },
  ];
  for (const c of COMPONENTS)
    if (!c.type)
      list.push({
        id: `view.component.${c.value}`,
        title: `Colour by ${c.title.toLowerCase()}`,
        group: "View",
        run: () =>
          app.setView({
            rotationComponent: null,
            colorBy: c.value,
            colorMode: "result",
            viewportScalar: null,
          }),
      });
  list.push(
    {
      id: "view.scale.auto",
      title: "Deformation scale: auto",
      group: "View",
      run: () => app.setView({ deformation: { mode: "auto" } }),
    },
    {
      id: "view.scale.true",
      title: "Deformation scale: true scale (×1)",
      group: "View",
      run: () => app.setView({ deformation: { mode: "true", value: 1 } }),
    },
    {
      id: "view.scale.double",
      title: "Deformation scale: double (×2)",
      group: "View",
      run: () => scaleBy(app, 2),
    },
    {
      id: "view.scale.half",
      title: "Deformation scale: halve (÷2)",
      group: "View",
      run: () => scaleBy(app, 0.5),
    },
    {
      id: "view.range.frame",
      title: "Legend range: this frame",
      group: "View",
      run: () => app.setView({ legendRange: { mode: "frame" } }),
    },
    {
      id: "view.range.run",
      title: "Legend range: whole run",
      group: "View",
      run: () => app.setView({ legendRange: { mode: "run" } }),
    },
  );
  return list;
}

export default {
  id: "transport",
  panels: [{ title: "Transport", slot: "under-centre", mount: mountTransport }],
  commands,
} satisfies Feature;
