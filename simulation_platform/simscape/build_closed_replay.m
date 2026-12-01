function build_closed_replay(prefix,cases)
if nargin<1, prefix=''; end
if nargin<2, cases=1:4; end
% Closed-loop physical SIL: actual discrete voltage PI, bridge gate generation,
% three finite bus capacitors, dynamic constant-power loads and current-loop storage.
program=fileparts(mfilename('fullpath'));rootdir=fileparts(program);dest=fullfile(rootdir,'results');cd(program);addpath(program);
if ~bdIsLoaded('casebridge_lib'),load_system('casebridge_lib');end
cbs=find_system('casebridge_lib','SearchDepth',1,'Type','Block');hit=find(contains(lower(string(cbs)),'regulated'),1);
if isempty(hit),close_system('casebridge_lib',0);ssc_build('casebridge');load_system('casebridge_lib');cbs=find_system('casebridge_lib','SearchDepth',1,'Type','Block');hit=find(contains(lower(string(cbs)),'regulated'),1);end
mdl='SST_AI_ClosedLoop';if bdIsLoaded(mdl),close_system(mdl,0);end;new_system(mdl);load_system('fl_lib');load_system('nesl_utility');
plant=add_block(cbs{hit},[mdl '/Four-winding QAB and three DC buses'],'Position',[505 95 725 328]);pp=get_param(plant,'PortHandles');
source=add_block('fl_lib/Electrical/Electrical Sources/DC Voltage Source',[mdl '/Regulated module input'],'Position',[270 88 312 135]);set_param(source,'v0','800');sp=get_param(source,'PortHandles');add_line(mdl,sp.LConn(1),pp.LConn(1),'autorouting','on');
g=add_block('fl_lib/Electrical/Electrical Elements/Electrical Reference',[mdl '/DC return'],'Position',[375 335 398 360]);gp=get_param(g,'PortHandles');
add_line(mdl,sp.RConn(1),gp.LConn(1),'autorouting','on');add_line(mdl,pp.RConn(1),gp.LConn(1),'autorouting','on');
sol=add_block('nesl_utility/Solver Configuration',[mdl '/Physical network solver'],'Position',[635 370 680 409]);pin=get_param(sol,'PortHandles');add_line(mdl,pin.RConn(1),pp.RConn(1),'autorouting','on');
for j=1:3
    in={'Bridge gates','Task power interface','Storage command interface'};unit={'1','W','W'};
    h=add_block('nesl_utility/Simulink-PS Converter',[mdl '/' in{j}],'Position',[418 125+j*51 450 152+j*51]);set_param(h,'Unit',unit{j});pin=get_param(h,'PortHandles');add_line(mdl,pin.RConn(1),pp.LConn(j+1),'autorouting','on');
    out={'Bus voltage','Winding current','Storage current'};outunit={'V','A','A'};
    h=add_block('nesl_utility/PS-Simulink Converter',[mdl '/' out{j}],'Position',[800 90+j*64 840 127+j*64]);set_param(h,'Unit',outunit{j});pin=get_param(h,'PortHandles');add_line(mdl,pp.RConn(j+1),pin.LConn(1),'autorouting','on');
    add_block('simulink/Sinks/To Workspace',[mdl '/' out{j} ' record'],'Position',[930 89+j*64 1050 121+j*64],'VariableName',sprintf('y%d',j),'SaveFormat','Timeseries');
    add_line(mdl,[out{j} '/1'],[out{j} ' record/1']);
end
% A sampled PI advances once per 50 us carrier period. Current sign during the 120 ns blanking
% interval selects the diode-clamped bridge polarity. A disabled secondary goes to freewheel.
add_block('simulink/Sources/Clock',[mdl '/Time'],'Position',[45 485 72 510]);
add_block('simulink/Discrete/Zero-Order Hold',[mdl '/Voltage sample'],'SampleTime','5e-5','Position',[830 440 895 475]);add_line(mdl,'Bus voltage/1','Voltage sample/1','autorouting','on');
add_block('simulink/Discrete/Unit Delay',[mdl '/Gate register'],'SampleTime','5e-5','InitialCondition','800*ones(3,1)','Position',[725 466 784 497]);add_line(mdl,'Voltage sample/1','Gate register/1','autorouting','on');
add_block('simulink/User-Defined Functions/MATLAB Function',[mdl '/Voltage PI'],'Position',[390 445 525 502]);
rt=sfroot;f=rt.find('-isa','Stateflow.EMChart','Path',[mdl '/Voltage PI']);
f.Script=sprintf('function phi=control(v,op)\npersistent z\nif isempty(z),z=zeros(3,1);end\ne=800-v; kp=[.0024;.002;.0023]; ki=[.78;.64;.72]; raw=op+kp.*e+ki.*z;phi=min(.85,max(-.85,raw)); z=z+5e-5*(e+(phi-raw)./kp);\nend');
f.ChartUpdate='DISCRETE';f.SampleTime='5e-5';
add_block('simulink/Sources/Constant',[mdl '/Equilibrium phase'],'Value','initialPhase','Position',[145 438 235 467]);add_line(mdl,'Gate register/1','Voltage PI/1','autorouting','on');add_line(mdl,'Equilibrium phase/1','Voltage PI/2');
add_block('simulink/Discrete/Memory',[mdl '/Commutation current'],'Position',[797 554 855 586]);add_line(mdl,'Winding current/1','Commutation current/1','autorouting','on');
add_block('simulink/User-Defined Functions/MATLAB Function',[mdl '/20 kHz modulator'],'Position',[117 550 300 626]);
f=rt.find('-isa','Stateflow.EMChart','Path',[mdl '/20 kHz modulator']);
f.Script=sprintf('function g=gate(t,ph,i,mode)\na=mod(2e4*t-[0;ph(:)]/(2*pi),1);g=2*double(a<.5)-1; dead=2e4*120e-9;blank=(a<dead)|((a>=.5)&(a<.5+dead));g(blank)=-sign(i(blank)); if mode==4 && t>=.0035, g(3)=0; end\nend');
add_block('simulink/Sources/Constant',[mdl '/Replay mode'],'Value','mode','Position',[28 632 92 657]);add_line(mdl,'Time/1','20 kHz modulator/1','autorouting','on');add_line(mdl,'Voltage PI/1','20 kHz modulator/2','autorouting','on');add_line(mdl,'Commutation current/1','20 kHz modulator/3','autorouting','on');add_line(mdl,'Replay mode/1','20 kHz modulator/4','autorouting','on');add_line(mdl,'20 kHz modulator/1','Bridge gates/1','autorouting','on');
for j=1:2
 nm={'Task demand replay','Battery setpoint replay'};v={'taskInput','storageInput'};ports={'Task power interface','Storage command interface'};
 add_block('simulink/Sources/From Workspace',[mdl '/' nm{j}],'Position',[55 162+j*65 220 194+j*65],'VariableName',v{j},'Interpolate','off','OutputAfterFinalValue','Holding final value');add_line(mdl,[nm{j} '/1'],[ports{j} '/1'],'autorouting','on');
end
set_param(mdl,'SolverType','Fixed-step','Solver','ode14x','FixedStep','1e-7','StopTime','.012','ReturnWorkspaceOutputs','on');
ws=get_param(mdl,'ModelWorkspace');
for k=cases
 d=readmatrix(fullfile(dest,sprintf('%sclosed_init_%d.csv',prefix,k)));phase=d(3:5)';i0=d(6:9)';p0=d(10:12);b0=d(13:15);p1=d(16:18);b1=d(19:21);
 assignin(ws,'initialPhase',phase);assignin(ws,'mode',k);
 ti=[0;.0035;.012];assignin(ws,'taskInput',setinterpmethod(timeseries([p0;p1;p1]/45,ti),'zoh'));assignin(ws,'storageInput',setinterpmethod(timeseries([b0;b1;b1]/45,ti),'zoh'));
 set_param(plant,'initial',mat2str(i0,16),'il0',mat2str(p0'/36000,16),'ib0',mat2str(b0'/36000,16));
 if isempty(prefix) && k==1,save_system(mdl,fullfile(program,[mdl '.slx']));end
 out=sim(mdl);tt=out.y1.Time;vals=tt;
 for j=1:3,rec=out.get(sprintf('y%d',j));a=squeeze(rec.Data);if size(a,1)~=length(tt),a=a.';end;vals=[vals a];end
 % Retain ten samples per microsecond for the first 200 us around the event; decimate other intervals.
 keep=mod((1:length(tt))',10)==1 | (tt>=.00348 & tt<=.00368);writematrix(vals(keep,:),fullfile(dest,sprintf('%sclosed_replay_%d.csv',prefix,k)));
end
close_system(mdl,0);
end
