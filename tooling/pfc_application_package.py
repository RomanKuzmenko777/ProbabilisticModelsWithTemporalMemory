"""Application wrapper and trace inspector. No changes to the scientific core."""
from pathlib import Path
import sys,json,math,random,argparse,hashlib
from dataclasses import dataclass,asdict
ROOT=Path(__file__).absolute().parents[1]
sys.path.insert(0,str(ROOT))
from src.experiments import tank_play_reset as kernel

@dataclass(frozen=True)
class InputRecord:
    tick:int
    time_s:float
    measured_level:float
    target:float

@dataclass(frozen=True)
class PreparedInput:
    tick:int
    error:float
    estimated_rate:float
    normalized_rate:float

class ObservationAdapter:
    def __init__(self,dt=.1,alpha=.7):
        self.dt,self.alpha=dt,alpha
        self.previous=None;self.rate=0.
    def prepare(self,record):
        derivative=0. if self.previous is None else (record.measured_level-self.previous)/self.dt
        self.rate=self.alpha*self.rate+(1-self.alpha)*derivative
        self.previous=record.measured_level
        error=min(1.,max(-1.,(record.target-record.measured_level)/record.target))
        normalized_rate=min(1.,max(-1.,self.rate/.8))
        return PreparedInput(record.tick,error,self.rate,normalized_rate)

class PFCCore:
    def __init__(self):
        self.profile=kernel.fixed._load_profile()
        self.controller=kernel.fixed._fresh_dynamic_controller(self.profile)
    def advance(self,prepared):
        q=float(self.controller.command((prepared.error,0.,prepared.normalized_rate)))
        c=self.controller
        masses={term:[float(c.mean_field.mass[term][s]) for s in kernel.mf.MICROSTATES] for term in c.terms}
        evidence=c.mean_field.diagnostics['term_evidence']
        return {'q':q,'transition_index':int(c.mean_field.step_index),
                'term_mu':{t:float(evidence[t]['mu']) for t in c.terms},'masses':masses,
                'mass_error':max(abs(sum(v)-1) for v in masses.values())}

class OutputAdapter:
    def __init__(self,profile,dt=.1,target=.65):
        self.dt=dt;self.play=0.;self.buffer=[]
        self.uff=(.32*math.sqrt(target)/.9)**2
        self.width=kernel.candidate._deadband(profile)
        with kernel._safe_path_resolution():self.conditioner=kernel.CommonOutputConditioner()
    def form(self,prepared,decision):
        previous=self.play
        post,branch,used,reset=kernel._apply_play(decision['q'],previous,prepared.error,self.width)
        self.play=float(post)
        _,_,request=kernel._conditioned_target_request(self.uff,.25*self.play)
        v=self.conditioner.condition(kernel.ControllerProposal(request,False,None,()),self.dt)
        sent=min(1.,max(0.,v.command/85.))
        code=round(sent*4095);decoded=code/4095
        applied=self.buffer[-2] if len(self.buffer)>=2 else 0.
        self.buffer.append(decoded)
        return {'previous_play':previous,'post_play':self.play,'reset':bool(reset),
                'sent':sent,'encoded':code,'decoded':decoded,'applied':applied}

class RunJournal:
    def __init__(self,folder):self.folder=Path(folder);self.folder.mkdir(exist_ok=True,parents=True);self.records=[]
    def append(self,input_record,prepared,decision,output,model_level):
        row={'input':asdict(input_record),'prepared':asdict(prepared),'decision':decision,'output':output,'model_level':model_level}
        self.records.append(row)
    def save(self,config):
        trace=self.folder/'trace.json';trace.write_text(json.dumps(self.records,ensure_ascii=False),encoding='utf-8')
        report={'config':config,'records':len(self.records),'one_transition_per_tick':all(r['decision']['transition_index']==r['input']['tick']+1 for r in self.records),
                'max_mass_error':max(r['decision']['mass_error'] for r in self.records),
                'max_decode_error':max(abs(r['output']['sent']-r['output']['decoded']) for r in self.records),
                'delay_mapping_correct':all(r['output']['applied']==(self.records[i-2]['output']['decoded'] if i>=2 else 0.) for i,r in enumerate(self.records)),
                'trace_sha256':hashlib.sha256(trace.read_bytes()).hexdigest(),'hardware':False}
        (self.folder/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        return report

class PFCApplication:
    def __init__(self,folder):
        self.input=ObservationAdapter();self.core=PFCCore();self.output=OutputAdapter(self.core.profile)
        self.journal=RunJournal(folder)
    def step(self,record,model_level):
        prepared=self.input.prepare(record)
        decision=self.core.advance(prepared)
        output=self.output.form(prepared,decision)
        assert decision['transition_index']==record.tick+1
        self.journal.append(record,prepared,decision,output,model_level)
        return output['applied']
    def run(self):
        cfg={'ticks':600,'period_s':.1,'target':.65,'initial_level':.4,'seed':2026102901,'sensor_noise_std':.003,'quantization_bits':12,'delay_ticks':2,'rate_alpha':.7,'error_scale':.65,'rate_scale':.8,'input_clip':[-1.,1.]}
        rng=random.Random(cfg['seed']);x=cfg['initial_level']
        for k in range(cfg['ticks']):
            y=round(min(1.,max(0.,x+rng.gauss(0,cfg['sensor_noise_std'])))*4095)/4095
            u=self.step(InputRecord(k,k*.1,y,cfg['target']),x)
            x=min(1.,max(0.,x+.1*(.9*math.sqrt(u)-.32*math.sqrt(x))))
        return self.journal.save(cfg)

def inspect_tick(folder,tick):
    records=json.loads((Path(folder)/'trace.json').read_text(encoding='utf-8'))
    if not 0<=tick<len(records):raise ValueError('tick outside saved run')
    return records[tick]

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['run','inspect']);parser.add_argument('--folder',type=Path,required=True);parser.add_argument('--tick',type=int,default=0)
    args=parser.parse_args()
    result=PFCApplication(args.folder).run() if args.mode=='run' else inspect_tick(args.folder,args.tick)
    print(json.dumps(result,ensure_ascii=True,indent=2))
