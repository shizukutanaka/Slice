"""Canvas overlay regression checks for the web viewer."""
import json
import shutil
import subprocess
import unittest
from pathlib import Path
from urllib.parse import unquote


class TestViewer(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "Node.js is unavailable")
    def test_canvas_uses_shape_as_well_as_color(self):
        html = (Path(__file__).resolve().parents[1] /
                "slice" / "viewer.html").read_text(encoding="utf-8")
        script = html.split("<script>", 1)[1].split("</script>", 1)[0]
        setup = """
const calls = [];
let dash = [], mark;
const context = {
  setLineDash: value => { dash = value; },
  drawImage() {}, beginPath() {}, lineTo() {},
  moveTo: () => { mark = 'bone'; },
  arc: () => { mark = 'joint'; },
  stroke: () => calls.push([mark, 'stroke', dash]),
  fill: () => calls.push([mark, 'fill', dash])
};
const toggle = {checked: true};
const document = {getElementById: id =>
  id === 'showPred' ? toggle : {getContext: () => context}};
class Image { width = 300; height = 300; }
"""
        exercise = """
doc = {skeleton: {frame: {width: 300, height: 300},
  bones: [['b', 'c'], ['a', 'b']], joints: {
    a: {x: 40, y: 100, state: 'observed'},
    b: {x: 120, y: 100, state: 'observed'},
    c: {x: 200, y: 100, state: 'predicted'}
}}};
draw();
const all = calls.splice(0);
toggle.checked = false;
toggle.onchange();
console.log(JSON.stringify({all, observed: calls}));
"""
        result = subprocess.run(["node", "-"], input=setup + script + exercise,
                                text=True, capture_output=True, check=True)
        observed_bone = ["bone", "stroke", []]
        observed_joint = ["joint", "fill", []]
        self.assertEqual(json.loads(result.stdout), {
            "all": [["bone", "stroke", [6, 4]], observed_bone,
                    observed_joint, observed_joint, ["joint", "stroke", []]],
            "observed": [observed_bone, observed_joint, observed_joint],
        })

    @unittest.skipUnless(shutil.which("node"), "Node.js is unavailable")
    def test_softbody_query_embeds_urlencoded_neural_model(self):
        html = (Path(__file__).resolve().parents[1] /
                "slice" / "viewer.html").read_text(encoding="utf-8")
        script = html.split("<script>", 1)[1].split("</script>", 1)[0]
        setup = """
const context = {
  setLineDash() {}, drawImage() {}, beginPath() {}, lineTo() {},
  moveTo() {}, arc() {}, stroke() {}, fill() {}
};
const document = {getElementById: () => ({getContext: () => context, style: {}})};
class Image { width = 300; height = 300; }
"""
        exercise = """
(async () => {
softbody3dEl.checked = true;
neuralModelJson = JSON.stringify({
  schema: 'slice.neural-constitutive/1.0',
  hidden_weights: [], hidden_biases: [], output_weights: [], output_biases: [],
  provenance: 'viewer unit fixture'
});
const normal = softbodyQuery();
const unity = softbodyQuery('?');
softbody3dEl.checked = false;
const off = softbodyQuery();
const encoded = normal.split('neural_model=')[1];
const decoded = JSON.parse(decodeURIComponent(encoded));
softbody3dEl.checked = true;

const sampleText = JSON.stringify({
  schema: 'slice.neural-constitutive-samples/1.0',
  samples: [
    {input: [0, 0, 0, 0, 0.5, 0], target: [0.7, 1.0, 0.8]},
    {input: [1, 1, 1, 1, 0.5, 1], target: [1.1, 1.1, 1.1]}
  ]
});
const trained = {
  schema: 'slice.neural-constitutive/1.0',
  hidden_weights: [], hidden_biases: [], output_weights: [], output_biases: [],
  provenance: 'trained fixture',
  training: {initial_train_loss: 0.2, final_train_loss: 0.1, final_validation_loss: 0.12}
};
let posted = null;
globalThis.fetch = async (url, opts) => {
  posted = {url, body: opts.body, method: opts.method};
  return {ok: true, text: async () => JSON.stringify(trained)};
};
neuralTrainFileEl.files = [{
  name: 'my samples.json', size: sampleText.length, text: async () => sampleText
}];
await neuralTrainFileEl.onchange();
const active = JSON.parse(neuralModelJson);
const queryAfterTraining = softbodyQuery();
console.log(JSON.stringify({
  normal, unity, off, provenance: decoded.provenance,
  trainUrl: posted && posted.url,
  trainMethod: posted && posted.method,
  trainSamplesSchema: JSON.parse(posted.body).schema,
  trainedProvenance: active.provenance,
  trainedInQuery: decodeURIComponent(queryAfterTraining.split('neural_model=')[1]).includes('trained fixture'),
  fileCleared: neuralTrainFileEl.value === '',
  status: neuralModelStatusEl.textContent
}));
})().catch(e => { console.error(e.stack || e); process.exit(1); });
"""
        result = subprocess.run(["node", "-"], input=setup + script + exercise,
                                text=True, capture_output=True, check=True)
        got = json.loads(result.stdout)
        self.assertTrue(got["normal"].startswith("&softbody=1&neural_model="))
        self.assertTrue(got["unity"].startswith("?softbody=1&neural_model="))
        self.assertNotIn("{", got["normal"])
        self.assertEqual(got["off"], "")
        self.assertEqual(got["provenance"], "viewer unit fixture")
        self.assertTrue(got["trainUrl"].startswith("/softbody-train?"))
        self.assertEqual(got["trainMethod"], "POST")
        self.assertIn("sample_name=my%20samples.json", got["trainUrl"])
        self.assertIn("base_model=", got["trainUrl"])
        self.assertIn(
            "viewer unit fixture",
            unquote(got["trainUrl"].split("base_model=", 1)[1]),
        )
        self.assertEqual(got["trainSamplesSchema"], "slice.neural-constitutive-samples/1.0")
        self.assertEqual(got["trainedProvenance"], "trained fixture")
        self.assertTrue(got["trainedInQuery"])
        self.assertTrue(got["fileCleared"])
        self.assertIn("trained model", got["status"])
