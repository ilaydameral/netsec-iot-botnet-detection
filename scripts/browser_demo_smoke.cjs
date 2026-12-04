// Optional real-browser QA. Set NETSEC_PLAYWRIGHT_MODULE to a Playwright install.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const crypto=require('node:crypto');
const {chromium}=require(process.env.NETSEC_PLAYWRIGHT_MODULE||'playwright');
const root=path.resolve(__dirname,'..');
const screenshots=path.join(root,'results/figures/demo');
const hash=p=>crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const bytesHash=b=>crypto.createHash('sha256').update(b).digest('hex');

(async()=>{
  fs.mkdirSync(screenshots,{recursive:true});
  const candidates=[process.env.NETSEC_BROWSER_EXECUTABLE,'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',chromium.executablePath()].filter(Boolean);
  const executablePath=candidates.find(p=>fs.existsSync(p));
  if(!executablePath)throw Error('A local Chrome/Chromium executable is required for browser QA.');
  const browser=await chromium.launch({executablePath,headless:true});
  const context=await browser.newContext({viewport:{width:1440,height:1000},acceptDownloads:true});
  const page=await context.newPage();const errors=[];page.on('pageerror',e=>errors.push(String(e)));
  const base='http://127.0.0.1:8501';const captures=[];const checks=[];
  async function screen(name){
    await page.waitForTimeout(500);
    await page.getByTestId('stMain').evaluate(el=>{el.scrollTop=0;});
    await page.screenshot({path:path.join(screenshots,name),fullPage:true});captures.push(name);
  }
  async function route(url,title){
    await page.goto(base+url,{waitUntil:'domcontentloaded'});
    await page.getByRole('heading',{name:title}).waitFor({timeout:30000});
    assert.equal(await page.getByTestId('stException').count(),0);
  }
  async function idle(){
    await page.waitForFunction(()=>document.querySelector('[data-testid="stApp"]')?.getAttribute('data-test-script-state')==='notRunning');
    await page.waitForTimeout(250);
  }
  async function downloaded(label){
    const promise=page.waitForEvent('download');await page.getByText(label,{exact:true}).click();
    const file=await promise;const bytes=await fs.promises.readFile(await file.path());
    await page.waitForTimeout(250);return bytes;
  }
  async function choose(label,value){
    await idle();
    const combo=page.getByRole('combobox',{name:label,exact:true});
    // Downloads scroll the page; finish scrolling before opening the popup.
    await combo.scrollIntoViewIfNeeded();await page.waitForTimeout(500);
    await combo.press('Escape');await combo.press('ArrowDown');
    await page.getByRole('option',{name:value,exact:true}).click();
    await idle();assert.equal(await combo.inputValue(),value);
    console.log('Selected '+label+': '+value);
  }
  try{
    await route('/',/daha önce görmediği bir IoT cihazında/);await screen('overview-desktop.png');checks.push('overview');
    await page.getByRole('button',{name:'Tek kayıt dene'}).click();
    await page.getByRole('heading',{name:'Toplu tahmin',exact:true}).waitFor();
    await page.getByRole('button',{name:'Tahmini çalıştır',exact:true}).click();
    await page.getByRole('heading',{name:'Tahmin sonucu · Kayıt 1',exact:true}).waitFor();
    await page.getByRole('switch',{name:'Gerçek etiketi göster'}).press('Space');
    await page.getByText(/Gerçek etiket Normal/).waitFor();checks.push('single-example-inference');
    await page.getByText('Örnek kayıtlar',{exact:true}).click();
    await page.getByText(/Şema doğrulandı/).waitFor();await screen('prediction-ready.png');
    await page.getByRole('button',{name:'Tahminleri üret',exact:true}).click();
    await page.getByRole('heading',{name:'Tahmin sonuçları',exact:true}).waitFor();
    await screen('prediction-results.png');checks.push('example-prediction');
    const combo=page.getByRole('combobox',{name:'Model',exact:true});
    await combo.fill('XGBoost');await page.getByRole('option',{name:'XGBoost',exact:true}).click();
    await page.getByRole('heading',{name:'Tahmin sonuçları',exact:true}).waitFor({state:'hidden'});checks.push('model-change-clears-output');
    await page.getByRole('button',{name:'Tahminleri üret',exact:true}).click();
    await page.getByRole('heading',{name:'Tahmin sonuçları',exact:true}).waitFor();
    const downloadPromise=page.waitForEvent('download');await page.getByText('Tahmin CSV indir',{exact:true}).click();
    const download=await downloadPromise;const csv=await fs.promises.readFile(await download.path(),'utf8');
    assert(csv.startsWith('row_number,prediction,predicted_class,probability_botnet,run_id,model_sha256,schema_sha256,threshold'));
    assert.equal(csv.trim().split('\n').length,33);checks.push('prediction-download');
    await page.waitForTimeout(500);
    await page.getByText('CSV yükle',{exact:true}).click();
    const uploader=page.getByTestId('stFileUploader').locator('input[type="file"]');
    await uploader.setInputFiles({name:'valid.csv',mimeType:'text/csv',buffer:fs.readFileSync(path.join(root,'app/assets/example.csv'))});
    await page.getByText(/Şema doğrulandı/).waitFor();
    await page.getByRole('button',{name:'Tahminleri üret',exact:true}).click();
    await page.getByRole('heading',{name:'Tahmin sonuçları',exact:true}).waitFor();checks.push('real-file-upload-and-xgb-prediction');
    await uploader.setInputFiles({name:'invalid.csv',mimeType:'text/csv',buffer:Buffer.from('wrong,binary_label\n1,0\n')});
    await page.getByText(/Eksik sütunlar/).waitFor();
    assert(await page.getByRole('button',{name:'Tahminleri üret',exact:true}).isDisabled());
    assert.equal(await page.getByRole('heading',{name:'Tahmin sonuçları',exact:true}).count(),0);
    await screen('invalid-upload.png');checks.push('invalid-upload-rejected-and-output-cleared');
    // Download the actual example, upload it again, and validate both real outputs.
    const sample=await downloaded('Örnek CSV indir');
    assert.equal(bytesHash(sample),hash(path.join(root,'app/assets/example.csv')));checks.push('example-download-byte-parity');
    const lines=sample.toString('utf8').trim().split(/\r?\n/),header=lines[0].split(','),rows=lines.slice(1).map(l=>l.split(','));
    const manifest=JSON.parse(fs.readFileSync(path.join(root,'app/artifacts.json'),'utf8'));
    const golden={};
    async function upload(name,buffer){
      await uploader.setInputFiles({name,mimeType:'text/csv',buffer});
      await idle();
    }
    async function predictAndRead(key,input,expectedRows){
      await page.getByText(/Şema doğrulandı/).waitFor();
      assert.equal(await page.getByRole('heading',{name:'Tahmin sonuçları',exact:true}).count(),0);
      await page.getByRole('button',{name:'Tahminleri üret',exact:true}).click();
      await page.getByRole('heading',{name:'Tahmin sonuçları',exact:true}).waitFor();
      const output=(await downloaded('Tahmin CSV indir')).toString('utf8').trim().split(/\r?\n/);
      const receipt=JSON.parse((await downloaded('Model ve işlem kaydı indir')).toString('utf8'));
      const result=output.slice(1).map(l=>l.split(','));assert.equal(result.length,expectedRows);
      assert.equal(receipt.input_sha256,bytesHash(input));assert.equal(receipt.rows,expectedRows);
      assert.equal(receipt.model,key);assert.equal(receipt.model_sha256,manifest.models[key].sha256);
      assert.equal(receipt.schema_sha256,manifest.schema.sha256);assert.equal(receipt.threshold,.5);
      result.forEach((r,i)=>{
        const p=Number(r[3]);assert(Number.isFinite(p)&&p>=0&&p<=1);assert.equal(Number(r[0]),i+1);
        assert.equal(Number(r[1]),p>=.5?1:0);assert.equal(r[2],p>=.5?'botnet':'benign');
        assert.equal(r[4],receipt.run_id);assert.equal(r[5],receipt.model_sha256);assert.equal(r[6],receipt.schema_sha256);assert.equal(Number(r[7]),.5);
      });
      return result.map(r=>Number(r[3]));
    }
    for(const [key,title] of [['rf','Random Forest'],['xgb','XGBoost']]){
      await choose('Model',title);await page.getByText(title+' · Eğitim cihazları 2–9',{exact:false}).waitFor();
      await upload(`${key}-roundtrip.csv`,sample);
      golden[key]=await predictAndRead(key,sample,32);checks.push(`${key}-uploaded-example-output-and-receipt`);
    }
    const reversed=Buffer.from([header.slice().reverse().join(','),...rows.map(r=>r.slice().reverse().join(','))].join('\n')+'\n');
    await upload('reordered.csv',reversed);await page.getByText('Sütunlar, kayıtlı modelin özgün özellik sırasına göre düzenlendi.').waitFor();
    assert.deepEqual(await predictAndRead('xgb',reversed,32),golden.xgb);checks.push('reordered-columns-identical-predictions');
    const bom=Buffer.concat([Buffer.from([0xef,0xbb,0xbf]),sample]);await upload('utf8-bom.csv',bom);
    assert.deepEqual(await predictAndRead('xgb',bom,32),golden.xgb);checks.push('utf8-bom-identical-predictions');
    const encodeCsv=(h,r)=>Buffer.from([h.join(','),...r.map(v=>v.join(','))].join('\n')+'\n');
    const replace=v=>{const r=rows.map(v=>v.slice());r[0][0]=v;return encodeCsv(header,r);};
    const duplicate=header.slice();duplicate[114]=duplicate[0];
    const invalidCases=[
      ['empty',Buffer.alloc(0),'CSV dosyası boş'],
      ['header-only',Buffer.from(lines[0]+'\n'),'veri satırı'],
      ['missing-column',encodeCsv(header.slice(0,-1),rows.map(r=>r.slice(0,-1))),'Eksik sütunlar'],
      ['extra-label',encodeCsv([...header,'binary_label'],rows.map(r=>[...r,'1'])),'Beklenmeyen sütunlar'],
      ['duplicate-column',encodeCsv(duplicate,rows),'tekrarlanan sütun'],
      ['malformed-row',Buffer.from(lines[0]+'\n1,2\n'),'değer sayısı'],
      ['unclosed-quote',Buffer.from(lines[0]+'\n"1,2\n'),'CSV yapısı okunamadı'],
      ['nan',replace('NaN'),'sayısal olmalı'],['infinity',replace('inf'),'NaN veya sonsuz'],
      ['empty-cell',replace(''),'NaN veya sonsuz'],['text',replace('hello'),'sayısal olmalı'],
      ['formula',replace('=1+1'),'sayısal olmalı'],['float32-overflow',replace('1e100'),'sayı aralığını'],
      ['invalid-encoding',Buffer.from([0xff,0xfe,0x00]),'UTF-8'],
      ['too-many-rows',Buffer.from(lines[0]+'\n'+('0,'.repeat(114)+'0\n').repeat(10001)),'En fazla 10,000']
    ];
    for(const [name,buffer,message] of invalidCases){
      await upload(`${name}.csv`,buffer);await page.getByText(message,{exact:false}).waitFor();
      assert(await page.getByRole('button',{name:'Tahminleri üret',exact:true}).isDisabled());
      assert.equal(await page.getByRole('heading',{name:'Tahmin sonuçları',exact:true}).count(),0);
      assert.equal(await page.getByTestId('stException').count(),0);checks.push('reject-'+name);
      console.log('Verified rejection: '+name);
    }
    // Exact accepted row boundary; synthetic zeros test software capacity only.
    const maximum=Buffer.from(lines[0]+'\n'+('0,'.repeat(114)+'0\n').repeat(10000));
    await upload('boundary-10000.csv',maximum);const boundary=await predictAndRead('xgb',maximum,10000);
    assert(boundary.every(v=>Math.abs(v-boundary[0])<1e-12));checks.push('10000-row-upload-predict-download');
    console.log('Verified 10,000-row prediction/download');
    await page.getByRole('button',{name:'Remove boundary-10000.csv',exact:true}).click();
    await page.getByText('Başlamak için bir CSV dosyası seçin veya örnek kayıtları kullanın.').waitFor();
    assert(await page.getByRole('button',{name:'Tahminleri üret',exact:true}).isDisabled());
    assert.equal(await page.getByRole('heading',{name:'Tahmin sonuçları',exact:true}).count(),0);checks.push('file-removal-clears-output');
    await upload('oversize.csv',Buffer.alloc(20*1024*1024+1,48));
    await page.getByText(/must be.*20.*MB|exceed.*20.*MB/i).waitFor();
    assert(await page.getByRole('button',{name:'Tahminleri üret',exact:true}).isDisabled());checks.push('oversize-file-rejected-in-browser');
    await upload('recovery.csv',sample);await predictAndRead('xgb',sample,32);checks.push('valid-recovery-after-rejections');
    const independent=await browser.newContext();const other=await independent.newPage();await other.goto(base+'/detect');
    await other.getByRole('heading',{name:'Toplu tahmin',exact:true}).waitFor();
    assert.equal(await other.getByRole('heading',{name:'Tahmin sonuçları',exact:true}).count(),0);
    await independent.close();checks.push('independent-browser-session-isolation');
    await route('/data','Veri keşfi');await screen('data-explorer.png');checks.push('data-explorer');
    await route('/results','Deney sonuçları');await screen('experiment-results.png');
    const summary=(await downloaded('Ana özet tablosunu indir')).toString('utf8').trim().split(/\r?\n/);
    assert.equal(summary.length,11);assert.deepEqual([...new Set(summary.slice(1).map(l=>l.split(',')[0]))].sort(),['dt','dummy','lr','rf','xgb']);
    checks.push('five-model-ten-row-summary-download');
    await page.getByRole('tab',{name:'Tam test duyarlılığı'}).click();await page.getByRole('heading',{name:'Modeller aynı; test kapsamı daha geniş'}).waitFor();
    await page.getByRole('tab',{name:'Keşifsel özellik seçimi'}).click();await page.getByRole('heading',{name:'Sınırlı pilotlar'}).waitFor();checks.push('all-result-tabs');
    await route('/model-card','Model kartı');await screen('model-card.png');checks.push('model-card');
    await choose('İncelenecek model','XGBoost');await page.getByRole('heading',{name:'XGBoost',exact:true}).waitFor();
    const card=await downloaded('Model kartını indir');assert.equal(bytesHash(card),hash(path.join(root,'app/MODEL_CARD.md')));
    checks.push('xgb-model-card-and-card-download');
    await page.setViewportSize({width:390,height:844});await route('/',/daha önce görmediği bir IoT cihazında/);await screen('overview-mobile.png');
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth+2));
    await route('/detect','Toplu tahmin');await screen('prediction-mobile.png');
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth+2));checks.push('mobile-no-page-overflow');
    assert.equal(errors.length,0,errors.join('\n'));
    // Diagnostic screenshots belong to a failed attempt, not the passing gallery.
    const failure=path.join(screenshots,'qa-failure.png');if(fs.existsSync(failure))fs.unlinkSync(failure);
    const result={status:'passed',verified_utc:new Date().toISOString(),browser_executable:executablePath,test_source_sha256:hash(__filename),
      browser_version:browser.version(),checks,page_errors:errors,screenshots:Object.fromEntries(captures.map(n=>['results/figures/demo/'+n,hash(path.join(screenshots,n))]))};
    fs.writeFileSync(path.join(root,'results/run_metadata/demo-browser-verification.json'),JSON.stringify(result,null,2)+'\n');
    console.log(JSON.stringify({status:result.status,checks:checks.length,screenshots:captures.length}));
  }catch(e){await page.screenshot({path:path.join(screenshots,'qa-failure.png'),fullPage:true});throw e;}
  finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
