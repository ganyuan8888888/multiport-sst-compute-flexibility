function replay_metered_carrier
% Independent Simscape replay with an explicit digital modulator clock.
% Save the delivered gate values, PI phase and state on a common 100 ns observation grid.
program=fileparts(mfilename('fullpath')); dest=fullfile(fileparts(program),'results');
cd(program);addpath(program);load_system('SST_AI_ClosedLoop');mdl='SST_AI_ClosedLoop';
closing=onCleanup(@()close_system(mdl,0));
rt=sfroot;f=rt.find('-isa','Stateflow.EMChart','Path',[mdl '/20 kHz modulator']);
% Integer carrier counts avoid roundoff at zero and half-period comparator crossings.
f.Script=sprintf(['function g=gate(t,ph,i,mode)\n' ...
'k=round(t/1e-7); a=mod(mod(k,500)/500-[0;ph(:)]/(2*pi),1);\n' ...
'g=2*double(a<.5)-1; blank=(a<.0024)|((a>=.5)&(a<.5024));\n' ...
'g(blank)=-sign(i(blank)); if mode==4 && k>=35000,g(3)=0;end\nend']);
f.ChartUpdate='DISCRETE';f.SampleTime='1e-7';
old=[mdl '/Commutation current'];position=get_param(old,'Position');
delete_line(mdl,'Winding current/1','Commutation current/1');delete_line(mdl,'Commutation current/1','20 kHz modulator/3');
delete_block(old);add_block('simulink/Discrete/Unit Delay',old,'InitialCondition','zeros(4,1)','SampleTime','1e-7','Position',position);
add_line(mdl,'Winding current/1','Commutation current/1','autorouting','on');
add_line(mdl,'Commutation current/1','20 kHz modulator/3','autorouting','on');
for j=1:2
    source={'20 kHz modulator','Voltage PI'};names={'issuedGate','issuedPhase'};
    add_block('simulink/Sinks/To Workspace',[mdl '/' names{j}],'VariableName',names{j},'SaveFormat','Timeseries');
    add_line(mdl,[source{j} '/1'],[names{j} '/1'],'autorouting','on');
end
ws=get_param(mdl,'ModelWorkspace');plant=[mdl '/Four-winding QAB and three DC buses'];
for k=1:2
    d=readmatrix(fullfile(dest,sprintf('closed_init_%d.csv',k))); initialPhase=d(3:5)';i0=d(6:9)';
    assignin(ws,'initialPhase',initialPhase);assignin(ws,'mode',k);
    p0=d(10:12);b0=d(13:15);p1=d(16:18);b1=d(19:21);ti=[0;.0035;.012];
    assignin(ws,'taskInput',setinterpmethod(timeseries([p0;p1;p1]/45,ti),'zoh'));
    assignin(ws,'storageInput',setinterpmethod(timeseries([b0;b1;b1]/45,ti),'zoh'));
    set_param(plant,'initial',mat2str(i0,16),'il0',mat2str(p0'/36000,16),'ib0',mat2str(b0'/36000,16));
    for ns=[100 50 25]
        out=sim(mdl,'FixedStep',num2str(ns*1e-9,16)); t=out.y1.Time;
        stride=round(100/ns);take=1:stride:numel(t);
        assert(max(abs(t(take)-(0:numel(take)-1)'*1e-7))<1e-12,'Meter clock mismatch');
        g=out.issuedGate;gate=squeeze(g.Data);if size(gate,1)~=numel(g.Time),gate=gate.';end
        assert(max(abs(t(take)-g.Time))<1e-12,'Gate clock mismatch');
        output=[t(take),gate];
        for j=1:2
            a=squeeze(out.get(sprintf('y%d',j)).Data);if size(a,1)~=numel(t),a=a.';end
            output=[output,a(take,:)];
        end
        % The gate telemetry is losslessly saved at every decision. Raw plant states use the same clock.
        name=fullfile(dest,sprintf('metered_carrier_%d_%03dns.mat',k,ns));
        phase=squeeze(out.issuedPhase.Data);phase_time=out.issuedPhase.Time;
        save(name,'output','phase','phase_time','-v7');
    end
end
end
