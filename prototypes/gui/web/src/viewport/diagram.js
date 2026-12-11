// One instance per visible recorded member. The static attributes carry the two
// layout offsets so mixed element formulations can share a single force texture.
const VS = `#version 300 es
precision highp float;
precision highp int;
layout(location=0) in vec3 a;
layout(location=1) in vec3 b;
layout(location=2) in vec3 axis;
layout(location=3) in vec2 offsets;
uniform mat4 mvp;
uniform highp sampler2D lowRow, highRow;
uniform int width, samples;
uniform bool envelope, outline;
uniform float scale;
out float value;
flat out float amplitude;
out vec3 position;
float atOffset(highp sampler2D row, float offset) {
 int k=int(offset);
 return texelFetch(row, ivec2(k%width,k/width),0).r;
}
void main(){
 if(samples>1){
   int station=outline ? gl_VertexID : gl_VertexID/2;
   float offset=offsets.x+float(station);
   float high=atOffset(highRow,offset), low=envelope?atOffset(lowRow,offset):0.;
   value=outline || gl_VertexID%2==1 ? high : low;
   amplitude=1.;
   position=mix(a,b,float(station)/float(samples-1))+axis*value*scale;
   gl_Position=mvp*vec4(position,1.);
   gl_Position.z-=0.00002*gl_Position.w;
   return;
 }
 vec2 low=vec2(-atOffset(highRow,offsets.x),atOffset(lowRow,offsets.y));
 vec2 high=vec2(-atOffset(lowRow,offsets.x),atOffset(highRow,offsets.y));
 amplitude=max(max(abs(high.x),abs(high.y)),max(abs(low.x),abs(low.y)));
 if(!envelope) low=vec2(0.);
 int k=gl_VertexID;
 // A middle station at the zero crossing keeps opposite-sign lobes separate.
 float mid=!envelope && high.x*high.y<0. ? high.x/(high.x-high.y) : .5;
 float t=outline ? float(int(k==1 || k==2 || k==6 || k==7)) : k<2 ? 0. : k<4 ? mid : 1.;
 if(outline && !envelope && (k==2 || k==3))t=0.;
 bool top=outline ? k<2 || k==4 || k==6 : (k%2==1);
 value=mix(top?high.x:low.x,top?high.y:low.y,t);
 position=mix(a,b,t)+axis*value*scale;
 gl_Position=mvp*vec4(position,1.);
 gl_Position.z-=0.00002*gl_Position.w;
}`;
const FS = `#version 300 es
precision highp float;
in float value;
flat in float amplitude;
in vec3 position;
uniform vec4 clipPlane;
uniform bool outline;
out vec4 color;
void main(){
 if(amplitude==0. || dot(position,clipPlane.xyz)>clipPlane.w) discard;
 color=vec4(value<0. ? vec3(.90,.38,.15) : vec3(.07,.57,.74), outline ? .96 : .45);
}`;

export function createDiagram(gl, program, texture) {
  const shader = program(VS, FS),
    u = shader.u;
  function geometry() {
    const vao = gl.createVertexArray(),
      instances = gl.createBuffer();

    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, instances);
    for (let i = 0; i < 4; i++) {
      gl.enableVertexAttribArray(i);
      gl.vertexAttribPointer(i, i === 3 ? 2 : 3, gl.FLOAT, false, 44, 12 * i);
      gl.vertexAttribDivisor(i, 1);
    }
    gl.bindVertexArray(null);
    return { vao, instances };
  }
  const straight = geometry(),
    curves = geometry();
  const textures = Array.from({ length: 4 }, texture);
  const rowBuffer = gl.createBuffer();
  let previous = [],
    count = 0,
    width = 1,
    curveCount = 0,
    indices = [],
    peak,
    prevRow,
    methods,
    incomplete;
  let previousMembers;
  const uploaded = [];
  const sizes = [];
  function upload(slot, values) {
    gl.activeTexture(gl.TEXTURE3 + slot);
    gl.bindTexture(gl.TEXTURE_2D, textures[slot]);
    if (uploaded[slot] === values) return;
    gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, rowBuffer);
    width = Math.min(2048, values.length);
    const height = Math.ceil(values.length / width);
    gl.bufferData(gl.PIXEL_UNPACK_BUFFER, width * height * 4, gl.STREAM_DRAW);
    gl.bufferSubData(gl.PIXEL_UNPACK_BUFFER, 0, values);
    if (sizes[slot] !== values.length) {
      gl.texImage2D(
        gl.TEXTURE_2D,
        0,
        gl.R32F,
        width,
        height,
        0,
        gl.RED,
        gl.FLOAT,
        0,
      );
      sizes[slot] = values.length;
    }
    gl.texSubImage2D(
      gl.TEXTURE_2D,
      0,
      0,
      0,
      width,
      height,
      gl.RED,
      gl.FLOAT,
      0,
    );
    gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
    uploaded[slot] = values;
  }
  return {
    draw(scene, vis, data, settings, mvp, plane, field) {
      if (!data) return null;
      const component = settings.component,
        envelope = data.envelope;
      const curved = field?.curved;
      const keys = [scene, vis, data.layout, component, curved?.samples];
      if (
        keys.some((v, i) => v !== previous[i]) ||
        (!indices.length && prevRow !== field) ||
        !sameMembers(previousMembers, curved?.members)
      ) {
        previousMembers = curved?.members;
        const attributes = [],
          curveAttributes = [];
        const positions = new Map(
          Array.from(previousMembers ?? [], (tag, i) => [tag, i]),
        );
        indices = [];
        for (let e = 0; e < scene.ne; e++) {
          if (!vis.show[e] || scene.src.elements[e].nodes.length !== 2)
            continue;
          const tag = scene.elemTag[e],
            entry = data.layout.byId.get(tag);
          const i = entry?.components.indexOf("i:" + component),
            j = entry?.components.indexOf("j:" + component);
          if (i == null || i < 0 || j < 0) continue;
          const axes = data.axes(tag),
            dir = axes?.[["My", "Vz"].includes(component) ? 2 : 1];
          if (!dir) continue;
          const [a, b] = scene.src.elements[e].nodes.map(scene.look);
          const axis = component === "Mz" ? Array.from(dir, (v) => -v) : dir;
          const ci = positions.get(tag);
          (ci == null ? attributes : curveAttributes).push(
            ...scene.pos.subarray(3 * a, 3 * a + 3),
            ...scene.pos.subarray(3 * b, 3 * b + 3),
            ...axis,
            ci == null ? entry.offset + i : ci * curved.samples,
            entry.offset + j,
          );
          indices.push({
            tag,
            offsets: [entry.offset + i, entry.offset + j],
            nodes: [a, b],
            axis,
          });
        }
        count = attributes.length / 11;
        curveCount = curveAttributes.length / 11;
        for (const [mesh, attrs] of [
          [straight, attributes],
          [curves, curveAttributes],
        ]) {
          gl.bindBuffer(gl.ARRAY_BUFFER, mesh.instances);
          gl.bufferData(
            gl.ARRAY_BUFFER,
            new Float32Array(attrs),
            gl.STATIC_DRAW,
          );
        }
        previous = keys;
        prevRow = null;
      }
      if (!indices.length) {
        prevRow = field;
        return null;
      }
      const lo = envelope?.min ?? data.values,
        hi = envelope?.max ?? lo;
      upload(0, lo);
      if (envelope) upload(1, hi);
      const governing = field?.peak;
      if (prevRow !== field) {
        const record =
          governing && indices.find((r) => r.tag === governing.member);
        const sources = new Set(indices.map((r) => field.interiorFor(r.tag)));
        incomplete = sources.has("interpolated");
        methods = [
          sources.has("equilibrium") && "Equilibrium with member loads",
          sources.has("recorded") && "Recorded sections",
          sources.has("interpolated") &&
            "Interpolated interiors · member loads may be unresolved",
        ]
          .filter(Boolean)
          .join(" · ");
        peak =
          record && field.interiorFor(record.tag) !== "interpolated"
            ? { ...governing, record }
            : null;
        prevRow = field;
      }
      const scale =
        settings.scale.mode === "auto"
          ? (scene.segLen * 0.24) / (Math.abs(governing?.value ?? 1) || 1)
          : settings.scale.value;
      gl.useProgram(shader.p);
      gl.uniformMatrix4fv(u.mvp, false, mvp);
      gl.uniform4fv(u.clipPlane, plane);
      gl.uniform1i(u.lowRow, 3);
      gl.uniform1i(u.highRow, envelope ? 4 : 3);
      gl.uniform1i(u.envelope, !!envelope);
      gl.uniform1i(u.width, Math.min(2048, lo.length));
      gl.uniform1i(u.samples, 0);
      gl.uniform1f(u.scale, scale);
      gl.bindVertexArray(straight.vao);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.uniform1i(u.outline, 0);
      if (count) gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 6, count);
      gl.uniform1i(u.outline, 1);
      if (count) gl.drawArraysInstanced(gl.LINES, 0, 8, count);
      if (curveCount) {
        const high = curved.max ?? curved.values,
          low = curved.min ?? high;
        upload(2, high);
        if (envelope) upload(3, low);
        gl.uniform1i(u.highRow, 5);
        gl.uniform1i(u.lowRow, envelope ? 6 : 5);
        gl.uniform1i(u.envelope, !!curved.min);
        gl.uniform1i(u.width, Math.min(2048, high.length));
        gl.uniform1i(u.samples, curved.samples);
        gl.bindVertexArray(curves.vao);
        gl.uniform1i(u.outline, 0);
        gl.drawArraysInstanced(
          gl.TRIANGLE_STRIP,
          0,
          2 * curved.samples,
          curveCount,
        );
        gl.uniform1i(u.outline, 1);
        gl.drawArraysInstanced(gl.LINE_STRIP, 0, curved.samples, curveCount);
        if (envelope) {
          gl.uniform1i(u.highRow, 6);
          gl.drawArraysInstanced(gl.LINE_STRIP, 0, curved.samples, curveCount);
        }
      }
      gl.depthMask(true);
      gl.disable(gl.BLEND);
      gl.bindVertexArray(null);
      gl.activeTexture(gl.TEXTURE0);
      return {
        scale,
        peak,
        methods,
        incomplete,
        calls: (count ? 2 : 0) + (curveCount ? (envelope ? 3 : 2) : 0),
      };
    },
    destroy() {
      for (const mesh of [straight, curves]) {
        gl.deleteVertexArray(mesh.vao);
        gl.deleteBuffer(mesh.instances);
      }
      gl.deleteBuffer(rowBuffer);
      gl.deleteProgram(shader.p);
      textures.forEach((t) => gl.deleteTexture(t));
    },
  };
}

function sameMembers(a, b) {
  return (
    a === b ||
    (a && b && a.length === b.length && a.every((tag, i) => tag === b[i]))
  );
}
