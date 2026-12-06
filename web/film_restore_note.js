// film_restore_note.js -- FilmNote (2026-11-25)
// A Note node with per-note font_size + italic styling. Text storage/editing is
// identical to the stock Note node (multiline STRING widget, properties.text),
// so workflows round-trip cleanly. UI-only node: isVirtualNode, never executed.
//
// ComfyUI stock note textarea renders at 10px normal (Comfy.TextareaWidget.FontSize
// default; there is no per-note override and MarkdownNote cannot shrink text), so
// FilmNote defaults to 8px italic -- visibly smaller -- with a font_size widget
// (6..32) and an italic toggle per note.

import { app } from "../../scripts/app.js";
import { ComfyWidgets } from "../../scripts/widgets.js";

const DEFAULT_FONT_SIZE = 8; // stock = 10px
const DEFAULT_ITALIC = true;
const STYLE_RETRY_FRAMES = 180; // ~3s at 60fps; DOM widgets attach lazily

function getTextArea(node) {
  const textWidget = node.widgets && node.widgets[0];
  if (!textWidget) return null;
  let el = textWidget.inputEl || textWidget.element;
  if (el && el.tagName !== "TEXTAREA") {
    el = el.querySelector("textarea") || el;
  }
  if (!el || el.tagName !== "TEXTAREA") return null;
  return el;
}

function styleKey(node) {
  return node.properties.fontSize + ":" + (node.properties.italic === false ? "n" : "i");
}

function applyStyle(node, attempt) {
  attempt = attempt || 0;
  const el = getTextArea(node);
  if (!el || !el.isConnected) {
    // DOM widgets attach only when the node is visible; retry while attached
    // to the graph, capped, and self-heal from onDrawBackground afterwards.
    if (attempt < STYLE_RETRY_FRAMES && node.graph) {
      requestAnimationFrame(() => applyStyle(node, attempt + 1));
    }
    return;
  }
  const fs = Number(node.properties.fontSize) || DEFAULT_FONT_SIZE;
  el.style.fontSize = fs + "px";
  el.style.fontStyle = node.properties.italic === false ? "normal" : "italic";
  node._styledKey = styleKey(node);
}

app.registerExtension({
  name: "film_restore_note.FilmNote",
  registerCustomNodes() {
    class FilmNote extends LGraphNode {
      static title = "Film Note";
      static category = "film_restore";

      constructor(title) {
        super(title);
        this.properties = Object.assign(
          { text: "", fontSize: DEFAULT_FONT_SIZE, italic: DEFAULT_ITALIC },
          this.properties || {}
        );
        this.isVirtualNode = true;
        this.serialize_widgets = true;
        const noteColors =
          (window.LGraphCanvas && window.LGraphCanvas.node_colors && window.LGraphCanvas.node_colors.yellow) ||
          { color: "#432", bgcolor: "#653", groupcolor: "#a88" };
        this.color = noteColors.color;
        this.bgcolor = noteColors.bgcolor;

        ComfyWidgets.STRING(
          this,
          "text",
          ["STRING", { default: this.properties.text, multiline: true }],
          app
        );

        this.addWidget("number", "font_size", this.properties.fontSize, (v) => {
          this.properties.fontSize = Number(v) || DEFAULT_FONT_SIZE;
          applyStyle(this);
        }, { min: 6, max: 32, step: 1 });

        this.addWidget("toggle", "italic", this.properties.italic, (v) => {
          this.properties.italic = v;
          applyStyle(this);
        });

        this.size = this.size || [440, 380];
        applyStyle(this);
      }

      onConfigure() {
        applyStyle(this);
      }

      onAdded() {
        applyStyle(this);
      }

      onDrawBackground() {
        // DOM may not have been attached when earlier applies ran; self-heal.
        if (this._styledKey !== styleKey(this)) applyStyle(this);
      }

      getTitle() {
        return this.title;
      }
    }

    FilmNote.category = "film_restore";
    window.LiteGraph.registerNodeType("FilmNote", FilmNote);
  }
});
