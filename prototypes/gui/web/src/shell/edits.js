import * as ui from "../ui/index.js";

export const dirty = edit => edit.dirty || !!edit.dirtyFiles?.length;

function listFiles(paths) {
  const files = paths.slice(0, 4).map(path => ui.h("li", {title: path}, path.split(/[\\/]/).at(-1)));
  if (paths.length > files.length)
    files.push(ui.h("li", {title: paths.slice(4).join("\n")}, "And " + (paths.length - 4) + " more"));
  return ui.h("ul", {class: "shell-dirty-files"}, files);
}

function choose(title, text, paths, actions) {
  return new Promise(resolve => {
    let result = "keep";
    const dialog = ui.createDialog({
      title,
      body: ui.h("div", null, ui.h("p", null, text), listFiles(paths)),
      actions: actions.map(([label, value, style, disabled]) => ({
                             label,
                             disabled,
                             variant: style,
                             autofocus: value === "keep",
                             onClick: close => {
                               result = value;
                               close();
                             }
                           })),
      onClose: () => {
        dialog.destroy();
        resolve(result);
      }
    });
    dialog.open();
  });
}

async function saveIncludes(app) {
  try {
    if (!(app.getState().edit.dirtyFiles?.length)) return true;
    if (await app.runCommand("editor.save-includes") === true && !app.getState().edit.dirtyFiles?.length)
      return true;
    ui.showToast({tone: "failed", title: "Included files still have unsaved edits"});
  } catch (error) {
    ui.showToast({tone: "failed", title: "Could not save included files", message: error.message});
  }
  return false;
}

export async function confirmRunEdits(app) {
  const {edit, commands, script} = app.getState();
  if (!edit.dirtyFiles?.length) return true;
  const choice = await choose(
      "Run with unsaved included files?",
      script.name + " uses these files. " +
          (edit.dirty ? "The entry script will be saved before running." : "Choose which versions to run."),
      edit.dirtyFiles, [
        ["Keep editing", "keep"], ["Run the saved files", "saved"],
        ["Save all and run", "save", "primary", !commands.has("editor.save-includes")]
      ]);
  return choice === "saved" || (choice === "save" && await saveIncludes(app));
}

export async function confirmOpenEdits(app, path) {
  const {edit, commands, script} = app.getState();
  const paths = [...(edit.dirty ? [script.path] : []), ...(edit.dirtyFiles ?? [])];
  const choice = await choose(
      "Open another script?", "Opening " + path.split(/[\\/]/).at(-1) + " will close these unsaved files.",
      paths, [
        ["Keep editing", "keep"],
        [
          "Discard and open", "discard", "danger",
          !!edit.dirtyFiles?.length && !commands.has("editor.discard-includes")
        ],
        [
          "Save and open", "save", "primary",
          (edit.dirty && edit.unsupported) ||
              (!!edit.dirtyFiles?.length && !commands.has("editor.save-includes"))
        ],
      ]);
  if (choice === "keep") return false;
  if (choice === "discard") {
    if (app.getState().edit.dirtyFiles?.length) await app.runCommand("editor.discard-includes");
    return true;
  }
  if (!await saveIncludes(app)) return false;
  if (app.getState().edit.dirty) await app.saveSource();
  if (!dirty(app.getState().edit)) return true;
  ui.showToast({
    tone: "failed",
    title: "Could not save",
    message: app.getState().edit.error ?? "Some files still have unsaved edits."
  });
  return false;
}
