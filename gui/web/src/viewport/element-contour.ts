import { createPeakReduction } from "./diagram-peak.js";
import { ELEMENT_CONTOUR, ELEMENT_CONTOUR_SMOOTH } from "./glsl.js";

export function createElementContour(gl, program, texture) {
  const flat = program(...ELEMENT_CONTOUR),
    smooth = program(...ELEMENT_CONTOUR_SMOOTH);
  let P = flat,
    u = P.u;
  const vao = gl.createVertexArray(),
    buffer = gl.createBuffer();
  const reduction = createPeakReduction(gl, program, texture);
  const textures = [texture(), texture()],
    uploaded = [];
  let previous = [],
    segments = 0,
    lines = 0,
    faces = 0,
    w = 0,
    h = 0,
    entries = [],
    rangeKey = [],
    limits,
    runRange = null,
    previousEnvelope = null;
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 20, 0);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 20, 12);
  gl.bindVertexArray(null);
  return {
    draw(scene, vis, eng, mvp, plane, disp, dispWidth, deform, ramps, style, format) {
      const { scalar, rows, scalarKind } = eng;
      if (!scalar || !rows) return "";
      const keys = [scene, vis, scalar.layout, scalar.component];
      if (keys.some((v, i) => v !== previous[i])) {
        const line = [],
          edge = [],
          face = [];
        entries = [];
        for (let e = 0; e < scene.ne; e++)
          if (vis.show[e]) {
            const tag = scene.elemTag[e],
              entry = scalar.layout.byId.get(tag);
            const k = entry?.components.indexOf(scalar.component) ?? -1;
            const off = k < 0 ? -1 : entry.offset + k;
            // Per-node offsets (nodal averaging): each vertex reads its own node's value.
            const nodal: Map<number, number> | undefined = k < 0 ? undefined : entry.nodeOffsets;
            if (nodal) for (const o of nodal.values()) entries.push({ tag, offsets: [o, o] });
            else if (off >= 0) entries.push({ tag, offsets: [off, off] });
            const add = (target, n) =>
              target.push(...scene.pos.subarray(n * 3, n * 3 + 3), n, nodal?.get(scene.nodeTags[n]) ?? off);
            for (let j = 2 * scene.segStart[e]; j < 2 * scene.segStart[e + 1]; j++) add(line, scene.segs[j]);
            for (let j = 2 * scene.edgeStart[e]; j < 2 * scene.edgeStart[e + 1]; j++)
              add(edge, scene.edges[j]);
            for (let j = 3 * scene.triStart[e]; j < 3 * scene.triStart[e + 1]; j++) add(face, scene.tris[j]);
          }
        segments = line.length / 5;
        lines = segments + edge.length / 5;
        faces = face.length / 5;
        const vertices = new Float32Array(line.length + edge.length + face.length);
        vertices.set(line);
        vertices.set(edge, line.length);
        vertices.set(face, line.length + edge.length);
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
        gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW);
        reduction.set(entries);
        previous = keys;
        rangeKey = [];
        previousEnvelope = null;
      }
      const lo = rows.min ?? rows,
        hi = rows.max ?? lo;
      const width = Math.min(2048, lo.length),
        height = Math.ceil(lo.length / width);
      if (!width) return "";
      const resize = width !== w || height !== h;
      if (resize) uploaded.length = 0;
      w = width;
      h = height;
      for (let slot = 0; slot < (lo === hi ? 1 : 2); slot++) {
        const values = slot ? hi : lo;
        gl.activeTexture(gl.TEXTURE3 + slot);
        gl.bindTexture(gl.TEXTURE_2D, textures[slot]);
        if (resize || !uploaded[slot])
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, w, h, 0, gl.RED, gl.FLOAT, null);
        if (values !== uploaded[slot] || resize) {
          const full = Math.floor(values.length / w),
            rest = values.length % w;
          if (full) gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, full, gl.RED, gl.FLOAT, values);
          if (rest) gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, full, rest, 1, gl.RED, gl.FLOAT, values, full * w);
          uploaded[slot] = values;
        }
      }
      if (!entries.length) return null;
      const key = [scalar, scalarKind, eng.range, eng.runEnvelope];
      if (key.some((v, i) => v !== rangeKey[i])) {
        const magnitude = scalarKind === "moment";
        const min = reduction.read(w, hi !== lo, magnitude ? 4 : 2),
          max = reduction.read(w, hi !== lo, magnitude ? 5 : 3);
        const minEntry = entries[min.index],
          maxEntry = entries[max.index];
        const value = (raw) => (magnitude ? Math.abs(raw) : raw);
        let abs = Math.max(Math.abs(min.raw), Math.abs(max.raw)),
          rangeLabel = "this frame";
        if (eng.range.mode === "run" && eng.runEnvelope) {
          if (previousEnvelope !== eng.runEnvelope) {
            runRange = 0;
            for (const entry of entries) {
              const off = entry.offsets[0];
              runRange = Math.max(
                runRange,
                Math.abs(eng.runEnvelope.min[off]),
                Math.abs(eng.runEnvelope.max[off]),
              );
            }
            previousEnvelope = eng.runEnvelope;
          }
          abs = runRange;
          rangeLabel = "whole run";
        } else if (eng.range.mode === "custom") {
          abs = Math.abs(eng.range.value);
          rangeLabel = "custom range";
        }
        if (hi !== lo && eng.range.mode !== "custom") rangeLabel = "envelope";
        limits = {
          lo: magnitude ? 0 : -abs,
          hi: abs,
          min: value(min.raw),
          max: value(max.raw),
          minTag: minEntry.tag,
          maxTag: maxEntry.tag,
          rangeLabel,
          diverging: !magnitude,
          minFrame: rows[min.low ? "minFrames" : "maxFrames"]?.[minEntry.offsets[0]],
          maxFrame: rows[max.low ? "minFrames" : "maxFrames"]?.[maxEntry.offsets[0]],
        };
        rangeKey = key;
      }
      P = scalar.smooth ? smooth : flat;
      u = P.u;
      gl.useProgram(P.p);
      gl.bindVertexArray(vao);
      gl.uniformMatrix4fv(u.mvp, false, mvp);
      gl.uniform4fv(u.clip, plane);
      // Only surface outlines get ink. Line elements and wireframes keep their result colours.
      gl.uniform2i(u.edgeRange, style === "wireframe" ? lines : segments, lines);
      gl.uniform1i(u.lowRow, 3);
      gl.uniform1i(u.highRow, hi === lo ? 3 : 4);
      gl.uniform1i(u.rowWidth, w);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, disp);
      gl.uniform1i(u.displacements, 2);
      gl.uniform1i(u.dispWidth, dispWidth);
      gl.uniform1f(u.deform, deform);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, scalarKind === "moment" ? ramps.seq : ramps.div);
      gl.uniform1i(u.ramp, 0);
      gl.uniform1i(u.absoluteValue, scalarKind === "moment");
      gl.uniform2f(u.range, limits.lo, limits.hi);
      if (style !== "wireframe") gl.drawArrays(gl.TRIANGLES, lines, faces);
      gl.drawArrays(gl.LINES, 0, lines);
      gl.bindVertexArray(null);
      return limits;
    },
    destroy() {
      reduction.destroy();
      gl.deleteProgram(flat.p);
      gl.deleteProgram(smooth.p);
      gl.deleteVertexArray(vao);
      gl.deleteBuffer(buffer);
      textures.forEach((t) => gl.deleteTexture(t));
    },
  };
}
