import type { Script } from "../contract.js";
import { createButton } from "./controls.js";
import { createDialog } from "./dialog.js";
import { h } from "./dom.js";

export function chooseScriptRoot(file: Script, openRoot: (path: string) => void, edit: () => void) {
  const roots = file.roots ?? [];
  const filename = (path: string) => path.split(/[\\/]/).at(-1) || path;
  const parents = file.includedBy ?? [];
  const dialog = createDialog({
    title: file.name,
    body: h(
      "div",
      { class: "ui-script-roots" },
      h(
        "p",
        null,
        parents.length
          ? (file.language === "python" ? "Imported by " : "Sourced by ") +
              parents.map(filename).join(", ") +
              "."
          : "This file appears to be part of a model. No standalone geometry was detected.",
      ),
      roots.length > 0 && h("p", null, "Choose a model to open."),
      roots.map((root) =>
        h(
          "div",
          { class: "ui-script-root" },
          createButton({
            label: filename(root),
            title: root,
            icon: "file-code",
            onClick: () => {
              dialog.close();
              openRoot(root);
            },
          }).el,
          h("span", { title: root }, h("bdi", { dir: "ltr" }, root.slice(0, -filename(root).length))),
        ),
      ),
      !roots.length &&
        createButton({
          label: "Try opening as a model",
          variant: "quiet",
          onClick: () => {
            dialog.close();
            openRoot(file.path);
          },
        }).el,
    ),
    actions: [
      { label: "Cancel" },
      {
        label: "Open file for editing",
        onClick: (close) => {
          close();
          edit();
        },
      },
    ],
    onClose: () => dialog.destroy(),
  });
  dialog.open();
}
