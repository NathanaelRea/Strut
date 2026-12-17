// Discard fragments beyond the model-local section plane. A zero normal disables it.
uniform vec4 u_clip;
in vec3 v_world;
void clipTest() {
  if (dot(u_clip.xyz, v_world) > u_clip.w)
    discard;
}
