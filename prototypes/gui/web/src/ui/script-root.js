import {createButton} from "./controls.js";
import {createDialog} from "./dialog.js";
import {h} from "./dom.js";

export function chooseScriptRoot(file, openRoot, edit) {
  const roots = file.roots ?? [];
  const dialog = createDialog({
    title: file.name,
    body:
        h("div", null,
          h("p", null,
            file.role +
                (file.includedBy?.length ? " · " + (file.language === "python" ? "Imported" : "Sourced") +
                         " by " + file.includedBy.join(", ") :
                                           "")),
          roots.length > 0 && h("p", null, "Open an entry script to run this model."),
          roots.map(root => createButton({
                              label: root,
                              onClick: () => {
                                dialog.close();
                                openRoot(root);
                              }
                            }).el)),
    actions: [
      {label: "Cancel"}, {
        label: "Open file for editing",
        onClick: close => {
          close();
          edit();
        }
      }
    ],
    onClose: () => dialog.destroy()
  });
  dialog.open();
}
