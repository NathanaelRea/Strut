import { cp, mkdir } from "node:fs/promises";

for (const entry of ["index.html", "kit.html", "styles"]) {
  await cp(entry, `dist/${entry}`, { recursive: true });
}

// Bundled fonts (SIL OFL 1.1): the Latin subset styles/fonts.css declares, plus each license.
const SANS = "node_modules/@fontsource-variable/ibm-plex-sans";
const MONO = "node_modules/@fontsource/ibm-plex-mono";
const FONTS = [
  [`${SANS}/files/ibm-plex-sans-latin-wght-normal.woff2`, "ibm-plex-sans-latin-wght-normal.woff2"],
  [`${MONO}/files/ibm-plex-mono-latin-400-normal.woff2`, "ibm-plex-mono-latin-400-normal.woff2"],
  [`${MONO}/files/ibm-plex-mono-latin-500-normal.woff2`, "ibm-plex-mono-latin-500-normal.woff2"],
  [`${MONO}/files/ibm-plex-mono-latin-600-normal.woff2`, "ibm-plex-mono-latin-600-normal.woff2"],
  [`${SANS}/LICENSE`, "OFL-IBM-Plex-Sans.txt"],
  [`${MONO}/LICENSE`, "OFL-IBM-Plex-Mono.txt"],
];
await mkdir("dist/fonts", { recursive: true });
for (const [from, to] of FONTS) await cp(from, `dist/fonts/${to}`);
