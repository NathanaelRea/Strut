// The Member panel and Inspector must show the same station data, including the final live envelope.
const envelopeCounts = new WeakMap();
export async function loadMember(app, element, frame, envelope) {
  const state = app.getState();
  const count = state.fields.manifest.data?.fields.find((field) => field.id === "memberForce")?.count;
  const cached = envelope && state.engineering.diagrams.get(JSON.stringify([element.id, "envelope"]))?.data;
  const refresh = cached && envelopeCounts.get(cached) !== count;
  const resource = await app.loadMemberDiagram(element.id, frame, envelope, !!refresh);
  if (envelope && resource?.data) envelopeCounts.set(resource.data, count);
  if (resource?.data) return { ...resource.data, tag: element.id };
  if (app.getState().selection.primary?.tag === element.id) {
    await app.prepareMemberForces(frame);
    const detail = app.memberDetail(frame);
    if (detail && !!detail.min === envelope) return { ...detail, tag: element.id };
  }
  return null;
}
