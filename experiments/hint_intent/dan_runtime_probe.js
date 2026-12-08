// Experimental dense mean-pooling inference only, never included in index.html.
(() => {
  const utf8 = new TextEncoder();
  function tokens(text, dim){
    const clean = Array.from(text.normalize("NFKC").toLowerCase().replace(/ß/g,"ss").trim()).slice(0,250).join("");
    const units=clean.match(/[a-z_][a-z_0-9.]*(?<!\.)|[0-9]+|[\u3400-\u9fff]/g) || [];
    if(!units.length)return [dim+1];
    const pieces=units.map(u=>"w:"+u);
    for(let i=1;i<units.length;i++)pieces.push("p:"+units[i-1]+":"+units[i]);
    return pieces.map(s=>{
      let h=2166136261;
      for(const b of utf8.encode(s))h=Math.imul(h^b,16777619)>>>0;
      return h%dim+1;
    });
  }
  function load(data){
    const {dim,width,classes}=data;
    if(!Number.isInteger(dim)||dim<1||dim>8192||!Number.isInteger(width)||width<1||width>128
       ||!Number.isInteger(classes)||classes<2||classes>32||data.q.length!==5)throw new Error("Unexpected model shape");
    const lengths=[(dim+2)*width,width*width,width,classes*width,classes];
    const [emb,w,b,v,c]=data.q.map(([s,x],i)=>{
      if(!Number.isFinite(s)||s<=0)throw new Error("Invalid scale");
      const bin=atob(x);
      if(bin.length!==lengths[i])throw new Error("Invalid model size");
      const a=new Int8Array(bin.length);
      for(let j=0;j<a.length;j++)a[j]=bin.charCodeAt(j);
      return [a,s];
    });
    const bytes=lengths.reduce((n,j)=>n+j,0);
    function logits(q){
      const ids=tokens(q,dim),h=new Float64Array(width),z=new Float64Array(width);
      for(const id of ids)for(let j=0;j<width;j++)h[j]+=emb[0][id*width+j];
      for(let j=0;j<width;j++)h[j]*=emb[1]/ids.length;
      const dense=(weight,bias,x,i)=>{
        let sum=0;
        for(let j=0;j<width;j++)sum+=weight[0][i*width+j]*x[j];
        return sum*weight[1]+bias[0][i]*bias[1];
      };
      for(let j=0;j<width;j++)z[j]=Math.max(0,dense(w,b,h,j));
      return Array.from({length:classes},(_,i)=>dense(v,c,z,i));
    }
    return {bytes,logits,tokens:q=>tokens(q,dim)};
  }
  globalThis.nnlabProbeLoad=load;
})();
