"""Offline tests: no model download, no execution of code from the datasets."""
import ast
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import sys
import types
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("prepare",ROOT/"scripts/prepare_ferrum_sft.py")
prep=importlib.util.module_from_spec(spec); spec.loader.exec_module(prep)


class Preparation(unittest.TestCase):
    def test_markdown(self):
        src="Example:\n\n```py\ndef f(x):\n    return x\n```\n\nDone."
        out=prep.format_answer(src,True)
        self.assertIn("```python\n",out)
        self.assertTrue(out.endswith("Done."))
        self.assertIsNone(prep.format_answer("```python\nif :\n```",True))
        self.assertIsNone(prep.format_answer("```python\nprint(1)",True))
        self.assertEqual(prep.format_answer("A short explanation."),"A short explanation.")

    def test_conversation(self):
        row={"lang":"python","query":"What does __slots__ do?","answer":"It declares instance attributes."}
        self.assertIsNotNone(prep.convert(row,"python","python_codefeedback"))
        row["lang"]="java"
        self.assertIsNone(prep.convert(row,"python","python_codefeedback"))
        self.assertIsNone(prep.convert({"messages":[{"role":"assistant","content":"Hi"},{"role":"user","content":"Hi"}]},"dialogue","x"))

    def test_guard(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/"FerrumBasic.json").write_text(json.dumps([{"prompt":"def f(x):\n    \"\"\"Count each occurrence in the supplied array and return the total count.\"\"\"\n","canonical_solution":"    return len(x)\n"}]))
            guard=prep.Decontam([root],True)
            self.assertTrue(guard.reject("Count each occurrence in the supplied array and return the total count."))
            self.assertFalse(guard.reject("How do I open a configuration file?"))

    def test_binary_and_batches(self):
        # Pull just Data from trainer without requiring a PyTorch install; fake to()
        # preserves arrays so that masking, batching and packing are directly tested.
        node=next(n for n in ast.parse((ROOT/"src/train_ferrum_sft.py").read_text()).body if isinstance(n,ast.ClassDef) and n.name=="Data")
        class Tensor:
            def __init__(self,a):self.a=a
            def to(self,_):return self.a
        ns={"np":np,"torch":types.SimpleNamespace(from_numpy=Tensor)}
        exec(compile(ast.Module(body=[node],type_ignores=[]),"<Data>","exec"),ns)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); writer=prep.Writer(root,"train")
            for n in (12,19,65,41,300):
                # EOT=0; USER=2; END=4; ASSISTANT=3. Only assistant tokens and end supervised.
                ids=[0,2,9,4,3]+[12]*(n-6)+[4]
                mask=[0]*5+[1]*(n-5)
                writer.write(ids,mask,[],"test")
            writer.close()
            data=ns["Data"](root,"train")
            plan=data.plan(1,512,3)
            self.assertEqual(sorted(i for batch in plan for i in batch),list(range(5)))
            self.assertEqual(plan,data.plan(1,512,3))
            for indices in plan:
                x,pos,labels,count,real,padded=data.batch(indices,"cpu")
                self.assertEqual(len(pos),count)
                self.assertTrue(np.all(np.isin(labels,[12,4])))
                self.assertLessEqual(padded,512)
                self.assertEqual(real,sum(int(data.lengths[i]) for i in indices))
                self.assertEqual(count,sum(int(data.lengths[i])-4 for i in indices))
                self.assertTrue(np.all(pos%x.shape[1]>=4))


if __name__=="__main__":unittest.main()
