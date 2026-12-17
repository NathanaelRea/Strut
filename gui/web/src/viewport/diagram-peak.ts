import { DIAGRAM_PEAK } from "./glsl.js";

export function createPeakReduction(gl, program, texture) {
  const P = program(...DIAGRAM_PEAK),
    input = texture(),
    buffers = [texture(), texture()];
  const fbo = gl.createFramebuffer(),
    vao = gl.createVertexArray(),
    result = new Uint32Array(4);
  const allocated = [];
  let length = 0,
    sourceWidth = 0;
  return {
    set(records) {
      length = records.length * 2;
      if (!length) return;
      sourceWidth = Math.min(1024, length);
      const height = Math.ceil(length / sourceWidth),
        offsets = new Uint32Array(sourceWidth * height);
      records.forEach(({ offsets: pair }, i) => offsets.set(pair, 2 * i));
      gl.activeTexture(gl.TEXTURE5);
      gl.bindTexture(gl.TEXTURE_2D, input);
      gl.texImage2D(
        gl.TEXTURE_2D,
        0,
        gl.R32UI,
        sourceWidth,
        height,
        0,
        gl.RED_INTEGER,
        gl.UNSIGNED_INT,
        offsets,
      );
    },
    read(rowWidth, envelope, metric = 1) {
      const viewport = gl.getParameter(gl.VIEWPORT);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.bindVertexArray(vao);
      gl.useProgram(P.p);
      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.BLEND);
      gl.uniform1i(P.u.metric, metric);
      gl.uniform1i(P.u.lo, 3);
      gl.uniform1i(P.u.hi, envelope ? 4 : 3);
      gl.uniform1i(P.u.source, 5);
      gl.uniform1i(P.u.rowWidth, rowWidth);
      let src = input,
        n = length,
        w = sourceWidth,
        pass = 0;
      do {
        const count = Math.ceil(n / 16),
          width = Math.min(1024, count),
          height = Math.ceil(count / width);
        const slot = pass % 2,
          dest = buffers[slot];
        gl.activeTexture(gl.TEXTURE6);
        gl.bindTexture(gl.TEXTURE_2D, dest);
        // Allocate at the first (largest) pass; smaller passes use its top-left rectangle.
        if (!allocated[slot] || allocated[slot][0] < width || allocated[slot][1] < height) {
          gl.texImage2D(
            gl.TEXTURE_2D,
            0,
            gl.RGBA32UI,
            width,
            height,
            0,
            gl.RGBA_INTEGER,
            gl.UNSIGNED_INT,
            null,
          );
          allocated[slot] = [width, height];
        }
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, dest, 0);
        gl.activeTexture(gl.TEXTURE5);
        gl.bindTexture(gl.TEXTURE_2D, src);
        gl.viewport(0, 0, width, height);
        gl.uniform1i(P.u.first, pass === 0);
        gl.uniform1i(P.u.n, n);
        gl.uniform1i(P.u.sourceWidth, w);
        gl.uniform1i(P.u.targetWidth, width);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        n = count;
        w = width;
        src = dest;
        pass++;
      } while (n > 1);
      gl.readPixels(0, 0, 1, 1, gl.RGBA_INTEGER, gl.UNSIGNED_INT, result);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(...viewport);
      gl.enable(gl.DEPTH_TEST);
      gl.bindVertexArray(null);
      gl.activeTexture(gl.TEXTURE0);
      return {
        index: result[1] >>> 1,
        end: result[1] & 1,
        low: !!result[2],
        raw: new Float32Array(result.buffer)[3],
      };
    },
    destroy() {
      [input, ...buffers].forEach((t) => gl.deleteTexture(t));
      gl.deleteFramebuffer(fbo);
      gl.deleteVertexArray(vao);
      gl.deleteProgram(P.p);
    },
  };
}
