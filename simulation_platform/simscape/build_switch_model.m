function build_switch_model
% Generate and execute an independent physical Simscape magnetic-link network.
program=fileparts(mfilename('fullpath')); rootdir=fileparts(program); dest=fullfile(rootdir,'results');
cd(program);addpath(program);
ssc_build('casebridge');
mdl='SST_FourPort_Switched'; if bdIsLoaded(mdl),close_system(mdl,0);end
new_system(mdl);load_system('fl_lib');load_system('nesl_utility');
src='fl_lib/Electrical/Electrical Sources/DC Voltage Source';
ref='fl_lib/Electrical/Electrical Elements/Electrical Reference';
load_system('casebridge_lib'); cb=find_system('casebridge_lib','SearchDepth',1,'Type','Block');hit=find(contains(lower(string(cb)),'magnetic link')); assert(isscalar(hit),'Four-winding link block missing or ambiguous');bridge=add_block(cb{hit},[mdl '/Four full bridges and coupled winding fluxes'],'Position',[450 95 650 330]);
L=diag([38 71 82 63])*1e-6+1.85e-3*ones(4); set_param(bridge,'L',mat2str(L,15),'R','[.016;.021;.024;.019]');
p=get_param(bridge,'PortHandles'); disp(p);disp(get_param(bridge,'PortConnectivity'));
for j=1:4
    tag=sprintf('Port %d DC source',j);h=add_block(src,[mdl '/' tag],'Position',[170 j*85 205 j*85+40]);
    set_param(h,'v0','800');pins=get_param(h,'PortHandles');
    ground=add_block(ref,[mdl '/' tag ' reference'],'Position',[100 j*85+35 125 j*85+60]);g=get_param(ground,'PortHandles');
    add_line(mdl,pins.RConn(1),g.LConn(1),'autorouting','on');
    add_line(mdl,pins.LConn(1),p.LConn(j),'autorouting','on');
end
g=add_block(ref,[mdl '/Link reference'],'Position',[730 310 755 335]);gp=get_param(g,'PortHandles');
add_line(mdl,p.RConn(1),gp.LConn(1),'autorouting','on');
s=add_block('nesl_utility/Solver Configuration',[mdl '/Network solver'],'Position',[700 380 745 420]);sp=get_param(s,'PortHandles');
add_line(mdl,sp.RConn(1),p.RConn(1),'autorouting','on');
source=add_block('simulink/Sources/From Workspace',[mdl '/Four switching functions'],'Position',[100 460 240 492],'VariableName','gateInput','Interpolate','off','OutputAfterFinalValue','Holding final value');
q=add_block('nesl_utility/Simulink-PS Converter',[mdl '/Gate interface'],'Position',[318 458 347 493]);qp=get_param(q,'PortHandles');
add_line(mdl,'Four switching functions/1','Gate interface/1');add_line(mdl,qp.RConn(1),p.LConn(5),'autorouting','on');
q=add_block('nesl_utility/PS-Simulink Converter',[mdl '/Current interface'],'Position',[765 150 800 185]);qp=get_param(q,'PortHandles');add_line(mdl,p.RConn(2),qp.LConn(1),'autorouting','on');
add_block('simulink/Sinks/To Workspace',[mdl '/Winding current record'],'Position',[860 148 1000 185],'VariableName','iWinding','SaveFormat','Timeseries');
add_line(mdl,'Current interface/1','Winding current record/1');
set_param(mdl,'SolverType','Fixed-step','Solver','ode14x','FixedStep','2.5e-8','StopTime','2e-4','ReturnWorkspaceOutputs','on');
% Supply both default playback and portable model-workspace data for direct Run.
d=readmatrix(fullfile(dest,'simscape_gates.csv'));gateInput=timeseries(d(:,2:5),d(:,1));gateInput=setinterpmethod(gateInput,'zoh');
i0=readmatrix(fullfile(dest,'simscape_initial.csv'));set_param(bridge,'initial',mat2str(i0(:),15));
ws=get_param(mdl,'ModelWorkspace');assignin(ws,'gateInput',gateInput);
save_system(mdl,fullfile(program,[mdl '.slx']));
for h=[1e-7 5e-8 2.5e-8]
    out=sim(mdl,'FixedStep',num2str(h,16));rec=out.iWinding;
    values=squeeze(rec.Data);if size(values,1)~=length(rec.Time),values=values.';end
    writematrix([rec.Time values],fullfile(dest,sprintf('simscape_%03dns.csv',round(h*1e9))));
end
writematrix([rec.Time values],fullfile(dest,'simscape_windings.csv'));
close_system(mdl,0);
end
