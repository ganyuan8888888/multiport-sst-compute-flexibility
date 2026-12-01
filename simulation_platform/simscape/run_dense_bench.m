function run_dense_bench
program=fileparts(mfilename('fullpath'));dest=fullfile(fileparts(program),'results');cd(program);addpath(program);
mdl='SST_FourPort_Switched';load_system(fullfile(program,[mdl '.slx']));
bl=find_system(mdl,'SearchDepth',1,'Name','Four full bridges and coupled winding fluxes');i0=readmatrix(fullfile(dest,'dense_init.csv'));set_param(bl{1},'initial',mat2str(i0(:),16));
d=readmatrix(fullfile(dest,'dense_gates.csv'));ws=get_param(mdl,'ModelWorkspace');g=setinterpmethod(timeseries(d(:,2:5),d(:,1)),'zoh');assignin(ws,'gateInput',g);
info=readmatrix(fullfile(dest,'dense_reference.csv'));final=d(end,1);
for ns=[50,25]
    step=ns*1e-9;out=sim(mdl,'StopTime',num2str(final,16),'FixedStep',num2str(step,16));
    rec=out.iWinding;t=rec.Time;v=squeeze(rec.Data);if size(v,1)~=length(t),v=v.';end
    mid=(t(1:end-1)+t(2:end))/2;gates=interp1(d(:,1),d(:,2:5),mid,'previous');i=(v(1:end-1,:)+v(2:end,:))/2;
    for j=1:48
        lower=((j-1)*6+5)/2e4;upper=j*6/2e4;keep=(mid>=lower & mid<upper);
        power=45*800*2e4/1000*sum((i(keep,:).*gates(keep,:)).*diff(t(1:sum(keep)+1)),1);
        calc(j,:)=[info(j,1:6),power,abs(power(1)-info(j,6)),power(1)-info(j,6)];
    end
    writematrix(calc,fullfile(dest,sprintf('dense_sps_%dns.csv',ns)));
end
close_system(mdl,0);
end
