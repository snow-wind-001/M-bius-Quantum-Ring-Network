"""Compact reversible storage for append-only, orthogonally protected source registries."""
import json

import numpy as np

from mqr.studies.fjord_memory import Learner, summary_bytes


class Compact(Learner):
    """Pack only the source IDs, never infer old source maps from the latest behavior."""
    def encode(self, record: bytes) -> bytes:
        head,origin = record[512:].split(b'\n',1)
        text,raw,share,fixed,paid,counts,null,ratio = json.loads(head)
        prior = json.loads(origin)
        ids = [self.bank.locations[w] for w,_,_ in prior]
        if paid>255 or any(a>=1024 for a,_ in ids) or len(prior)>16:
            return b'J'+record
        vals = np.array([raw,share,*null,ratio],dtype='<f8')
        parts = [b'B',record[:512],bytes([fixed,paid,len(ids)]),vals.tobytes(),
                 np.array(counts,dtype=np.uint8).tobytes()]
        for (slot,j),(_,row,usage) in zip(ids,prior,strict=True):
            code = sum(a<<(3*i) for i,a in enumerate(row))
            parts.extend([(slot*64+j).to_bytes(2,'little'),code.to_bytes(3,'little'),
                          np.asarray(usage,dtype='<f8').tobytes()])
        return b''.join(parts)+text.encode()

    def decode(self, record: bytes) -> bytes:
        if record[:1]==b'J':
            return record[1:]
        if record[:1]!=b'B' or len(record)<621:
            raise ValueError('Invalid standby header')
        fixed,paid,n = record[513:516]
        raw,share,x,y,ratio = np.frombuffer(record[516:556],dtype='<f8').tolist()
        counts = np.frombuffer(record[556:620],dtype=np.uint8).reshape(8,8).tolist()
        prior = []
        for start in range(620,620+13*n,13):
            slot,j = divmod(int.from_bytes(record[start:start+2],'little'),64)
            name = self.bank.blocks[slot].names[j]
            code = int.from_bytes(record[start+2:start+5],'little')
            row = [(code>>(3*i))&7 for i in range(8)]
            usage = np.frombuffer(record[start+5:start+13],dtype='<f8').item()
            prior.append([name,row,usage])
        text = record[620+13*n:].decode()
        head = summary_bytes([text,raw,share,bool(fixed),paid,counts,[x,y],ratio])
        return record[1:513]+head+b'\n'+summary_bytes(prior)

