// Regression check for page introductions hidden beneath Streamlit's header.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const crypto=require('node:crypto');
const {chromium}=require(process.env.NETSEC_PLAYWRIGHT_MODULE||'playwright');
const root=path.resolve(__dirname,'..');
const hash=p=>crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const pages=[['overview','/',/daha önce görmediği bir IoT cihazında/],['data','/data','Veri keşfi'],['detect','/detect','Toplu tahmin'],
             ['results','/results','Deney sonuçları'],['model-card','/model-card','Model kartı']];
const layouts=[{name:'desktop-expanded',width:1440,height:1000,sidebar:'expanded'},
               {name:'desktop-collapsed',width:1440,height:1000,sidebar:'collapsed'},
               {name:'narrow',width:556,height:700},{name:'mobile',width:390,height:844}];
(async()=>{
 const executablePath=[process.env.NETSEC_BROWSER_EXECUTABLE,'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',chromium.executablePath()].filter(Boolean).find(p=>fs.existsSync(p));
 const browser=await chromium.launch({executablePath,headless:true});
 const checks=[],errors=[],screenshots={};
 const directory=path.join(root,'results/figures/demo-layout');fs.mkdirSync(directory,{recursive:true});
 try{
  for(const layout of layouts){
   const context=await browser.newContext({viewport:{width:layout.width,height:layout.height}});
   const page=await context.newPage();page.on('pageerror',e=>errors.push(String(e)));
   for(const [name,url,title] of pages){
    await page.goto('http://127.0.0.1:8501'+url,{waitUntil:'domcontentloaded'});
    await page.getByRole('heading',{name:title,exact:typeof title==='string'}).waitFor({timeout:30000});
    const expand=page.getByRole('button',{name:'Expand sidebar',exact:true}),collapse=page.getByRole('button',{name:'Collapse sidebar',exact:true});
    if(layout.sidebar==='collapsed'){
      if(await page.getByTestId('stSidebar').getAttribute('data-collapsed')==='false'){
        await page.getByTestId('stSidebar').hover();await collapse.click();
      }
      await expand.waitFor({state:'visible'});
    }
    if(layout.sidebar==='expanded'){
      if(await expand.isVisible())await expand.click();
      await page.waitForFunction(()=>document.querySelector('[data-testid="stSidebar"]')?.getAttribute('data-collapsed')==='false');
    }
    await page.getByTestId('stMain').evaluate(e=>{e.scrollTop=0;});await page.waitForTimeout(500);
    const measurement=await page.evaluate(()=>{
      const header=document.querySelector('[data-testid="stHeader"]').getBoundingClientRect();
      const intro=document.querySelector('.eyebrow'),title=document.querySelector('h1');
      const visible=e=>{
        const r=e.getBoundingClientRect();
        const uncovered=[.1,.5,.9].every(f=>{
          const hit=document.elementFromPoint(r.x+Math.min(5,r.width/2),r.y+r.height*f);
          return hit===e||e.contains(hit);
        });
        return {top:r.top,bottom:r.bottom,uncovered};
      };
      return {header_bottom:header.bottom,intro:visible(intro),title:visible(title),
              sidebar_collapsed:document.querySelector('[data-testid="stSidebar"]')?.getAttribute('data-collapsed'),
              viewport_width:innerWidth,page_width:document.documentElement.scrollWidth};
    });
    const id=layout.name+'/'+name;
    assert(measurement.intro.top>=measurement.header_bottom+8,`${id}: intro overlaps header ${JSON.stringify(measurement)}`);
    assert(measurement.intro.uncovered && measurement.title.uncovered,`${id}: text occluded`);
    assert(measurement.page_width<=measurement.viewport_width+2,`${id}: horizontal page overflow`);
    assert.equal(await page.getByTestId('stException').count(),0,id);
    if(layout.sidebar)assert.equal(measurement.sidebar_collapsed,String(layout.sidebar==='collapsed'),`${id}: sidebar state`);
    const relative=`results/figures/demo-layout/${layout.name}-${name}.png`;
    await page.screenshot({path:path.join(root,relative)});screenshots[relative]=hash(path.join(root,relative));
    checks.push({id,...measurement});
   }
   await context.close();
  }
  assert.equal(errors.length,0,errors.join('\n'));
  const result={status:'passed',verified_utc:new Date().toISOString(),browser_version:browser.version(),
    app_source_sha256:hash(path.join(root,'app/streamlit_app.py')),test_source_sha256:hash(__filename),
    checks,page_errors:errors,screenshots};
  fs.writeFileSync(path.join(root,'results/run_metadata/demo-layout-verification.json'),JSON.stringify(result,null,2)+'\n');
  console.log(JSON.stringify({status:'passed',page_layout_checks:checks.length,screenshots:Object.keys(screenshots).length}));
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
